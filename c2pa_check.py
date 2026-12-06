"""C2PA provenance verification for ForgeScan.

C2PA is *cryptographic provenance*, not a classifier. It answers:
  - Is there a signed manifest?  Does the signature / hash binding still verify?
  - Who signed it (issuer) and with what tool (claim_generator)?
  - Do the signed assertions say the content is AI-generated (IPTC digitalSourceType)?
It does NOT produce a probability. Do not show "% human" from C2PA.
"""
import io
import json

from c2pa import Reader

# IPTC digital source types that a signer can assert (last path segment).
AI_SOURCE_TYPES = {
    "trainedAlgorithmicMedia": "Fully AI-generated",
    "compositeWithTrainedAlgorithmicMedia": "Composite that includes AI-generated elements",
    "algorithmicMedia": "Algorithmically generated",
    "algorithmicallyEnhanced": "Algorithmically enhanced",
}
CAPTURE_SOURCE_TYPES = {
    "digitalCapture": "Captured by a digital camera/sensor",
    "computationalCapture": "Computational capture (e.g. phone camera)",
    "negativeFilm": "Scanned from film",
    "minorHumanEdits": "Captured, with minor human edits",
}
# Vendors whose signing libraries are used by generative-AI products. A "composite" source type
# from one of these (e.g. Google's C2PA Core Generator Library) is how their AI edits/images are labelled.
AI_VENDORS = ("google", "openai", "microsoft", "midjourney", "meta", "firefly", "stability")
AI_GENERATOR_HINTS = ("dall", "firefly", "midjourney", "openai", "imagen", "gemini",
                      "stable diffusion", "sdxl", "bing image creator", "designer")


def _source_types(manifest: dict) -> list[str]:
    """Collect digitalSourceType values from c2pa.actions(.v2) assertions."""
    found = []
    for a in manifest.get("assertions", []):
        if not a.get("label", "").startswith("c2pa.actions"):
            continue
        for act in a.get("data", {}).get("actions", []):
            dst = act.get("digitalSourceType") or \
                (act.get("parameters") or {}).get("digitalSourceType")
            if dst:
                found.append(dst.rstrip("/").split("/")[-1])
    return found


def interpret(store: dict, validation_state: str) -> dict:
    """Turn a raw C2PA manifest store into a ForgeScan provenance summary."""
    m = store["manifests"][store["active_manifest"]]
    sig = m.get("signature_info") or {}
    gen = " ".join(
        g.get("name", "") + " " + str(g.get("version", ""))
        for g in m.get("claim_generator_info", [])
    ).strip() or m.get("claim_generator", "")
    src = _source_types(m)
    ai_types = [s for s in src if s in AI_SOURCE_TYPES]
    cap_types = [s for s in src if s in CAPTURE_SOURCE_TYPES]
    gen_hint = any(h in gen.lower() for h in AI_GENERATOR_HINTS)

    # validation_state: "Valid" | "Trusted" | "Invalid"  (Trusted = chains to a trust list)
    integrity_ok = validation_state in ("Valid", "Trusted")
    trusted = validation_state == "Trusted"

    if not integrity_ok:
        claim = "tampered_or_invalid"
        text = "A C2PA manifest is present but failed validation (altered after signing or bad signature)."
    elif ai_types:
        claim = "ai_generated"
        text = f"Signer declares: {AI_SOURCE_TYPES[ai_types[0]]}."
    elif "composite" in src and any(v in (gen + " " + str(sig.get("issuer"))).lower() for v in AI_VENDORS):
        claim = "ai_likely"
        text = (f"Signed by {sig.get('issuer') or 'an AI vendor'} as a composite (combined content), the label that AI "
                "vendors' tools attach to generated or AI-edited images. Strongly suggests AI generation or editing, "
                "but the manifest does not say \"AI\" explicitly.")
    elif cap_types:
        claim = "captured"
        text = f"Signer declares: {CAPTURE_SOURCE_TYPES[cap_types[0]]}."
    elif gen_hint:
        claim = "ai_generated"
        text = f"Created with {gen} (known generative tool), no explicit source type."
    else:
        claim = "edited_or_unspecified"
        text = "Signed history exists but makes no AI / camera-capture claim."

    # Evidence strength = how much to trust the *claim* (NOT a probability of AI/human).
    if not integrity_ok:
        strength = "none"
    elif trusted:
        strength = "high"        # signature verifies AND issuer is on a trust list
    else:
        strength = "medium"      # integrity verified, issuer unknown / untrusted
    return {
        "present": True,
        "validation_state": validation_state,
        "integrity_ok": integrity_ok,
        "trusted_issuer": trusted,
        "claim": claim,
        "claim_text": text,
        "evidence_strength": strength,
        "issuer": sig.get("issuer"),
        "signed_at": sig.get("time"),
        "claim_generator": gen,
        "title": m.get("title"),
        "source_types": src,
        "validation_errors": [
            e.get("code") for e in (store.get("validation_status") or [])
            if "failure" in str(e.get("code", "")).lower() or "mismatch" in str(e.get("code", "")).lower()
        ],
    }


def verify_c2pa(raw: bytes, mime: str) -> dict:
    """Read + validate the C2PA manifest of an uploaded image. Never raises."""
    try:
        with Reader(mime, io.BytesIO(raw)) as r:
            store = json.loads(r.json())
            state = r.get_validation_state() or "Invalid"
        return interpret(store, state)
    except Exception as exc:
        msg = str(exc)
        if "ManifestNotFound" in msg or "No manifest" in msg or "JumbfNotFound" in msg:
            return {"present": False, "claim": "none",
                    "claim_text": "No C2PA manifest found (absence proves nothing: most images carry none, "
                                  "and social platforms often strip it)."}
        return {"present": False, "claim": "error", "claim_text": f"C2PA could not be read: {msg[:160]}"}


def combine(c2pa: dict, ai_likelihood: float, threshold: float, raiw: dict | None = None) -> dict:
    """Final verdict policy: signed claims outrank the ML guess; ML is the fallback."""
    ml_ai = ai_likelihood >= threshold
    if c2pa.get("integrity_ok") and c2pa["claim"] == "ai_generated":
        return {"verdict": "ai_generated", "basis": "c2pa_claim",
                "note": "Provenance manifest declares AI generation."}
    if c2pa.get("integrity_ok") and c2pa["claim"] == "captured":
        return {"verdict": "likely_authentic" if not ml_ai else "conflict",
                "basis": "c2pa_claim" if not ml_ai else "c2pa_vs_model",
                "note": "Signed camera-capture claim." if not ml_ai else
                        "Signed capture claim conflicts with the ML score; review manually."}
    if c2pa.get("integrity_ok") and c2pa["claim"] == "ai_likely":
        return {"verdict": "ai_likely", "basis": "c2pa_claim",
                "note": "Signed provenance from an AI vendor marks this image as a composite, consistent with AI generation or editing."}
    if c2pa.get("claim") == "tampered_or_invalid":
        return {"verdict": "suspicious", "basis": "c2pa_invalid",
                "note": "Manifest failed validation; image altered after signing or forged."}
    label = (raiw or {}).get("label")
    if label == "ai":
        prov = raiw.get("provider")
        return {"verdict": "ai_generated", "basis": "raiw_classifier",
                "note": "Pixel classifier says AI-generated" + (f" (likely provider: {prov})." if prov else ".")}
    return {"verdict": "ai_generated" if ml_ai else "real", "basis": "ml_model",
            "note": "No usable provenance or confident pixel-classifier result; verdict is the probabilistic ML estimate."}
