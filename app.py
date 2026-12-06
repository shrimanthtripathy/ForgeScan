"""ForgeScan API - AI-based image forgery detection backend.

Pretrained Hugging Face image classifier(s) (real ML inference) are combined
with classical forensics (Error Level Analysis, EXIF, SHA-256 hash).
"""
import base64
import hashlib
import io
import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import ExifTags, Image, ImageChops, ImageEnhance, ImageStat
from transformers import pipeline

from c2pa_check import combine, verify_c2pa
from ensemble import aggregate
from raiw_check import classify_raiw

# Single detector: Organika/sdxl-detector (non-commercial licence). AI score >= 0.5 => AI-generated.
# (config.json, if present, overrides these; delete it or edit it to change the setup.)
MODEL_IDS = [
    "Organika/sdxl-detector",
]
RULE = "model:Organika/sdxl-detector"
AI_THRESHOLD = 0.50  # combined AI score at or above this => "AI-generated", otherwise "Real"
CONFIG = {}
if (Path(__file__).parent / "config.json").exists():
    CONFIG = json.loads((Path(__file__).parent / "config.json").read_text())
    MODEL_IDS, RULE, AI_THRESHOLD = CONFIG["models"], CONFIG["rule"], CONFIG["threshold"]
    print(f"Loaded config.json: rule={RULE} threshold={AI_THRESHOLD}")
MAX_BYTES = 10 * 1024 * 1024
SUSPECT_WORDS = ("artificial", "fake", "generated", "synthetic")
EDIT_TOOLS = (
    "photoshop", "gimp", "lightroom", "snapseed", "canva", "picsart",
    "pixlr", "paint.net", "affinity", "midjourney", "stable diffusion", "dall",
)

detectors = []
for mid in MODEL_IDS:
    try:
        print(f"Loading model: {mid}")
        detectors.append((mid, pipeline("image-classification", model=mid)))
    except Exception as exc:  # keep the app alive if one model fails to load
        print(f"WARNING: could not load {mid}: {exc}")
if not detectors:
    raise RuntimeError("No detection model could be loaded.")
print(f"{len(detectors)} model(s) loaded.")

app = FastAPI(title="ForgeScan API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
BASE_DIR = Path(__file__).parent


def is_suspect(label: str) -> bool:
    """True if the model label means AI-generated / manipulated."""
    l = label.lower()
    return l == "ai" or any(w in l for w in SUSPECT_WORDS)


def make_ela(img: Image.Image, quality: int = 90):
    """Error Level Analysis: re-save as JPEG and amplify the difference."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = ImageChops.difference(img, resaved)
    max_diff = max(e[1] for e in diff.getextrema()) or 1
    ela = ImageEnhance.Brightness(diff).enhance(255.0 / max_diff)
    stat = ImageStat.Stat(diff)
    mean = sum(stat.mean) / 3
    std = sum(stat.stddev) / 3
    ela.thumbnail((900, 900))
    out = io.BytesIO()
    ela.save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode(), mean, std


def read_exif(img: Image.Image) -> dict:
    data = {}
    exif = img.getexif()
    merged = dict(exif)
    try:
        merged.update(exif.get_ifd(0x8769))  # camera / exposure sub-block
    except Exception:
        pass
    for tag_id, val in merged.items():
        if isinstance(val, bytes):
            continue
        data[ExifTags.TAGS.get(tag_id, str(tag_id))] = str(val)[:200]
    return data


@app.get("/")
def home():
    """Serve the website."""
    return FileResponse(BASE_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "models": [m for m, _ in detectors]}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File too large (max 10 MB)")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception:
        raise HTTPException(400, "Not a valid image file")

    rgb = img.convert("RGB")
    fmt, size, mode = img.format, img.size, img.mode

    # ---- real model inference (every detector) ----
    per_model = []
    for mid, clf in detectors:
        results = clf(rgb)  # [{'label': ..., 'score': ...}, ...]
        ai = sum(r["score"] for r in results if is_suspect(r["label"]))
        per_model.append({
            "name": mid,
            "ai_score": round(ai, 4),
            "scores": [{"label": r["label"], "score": round(r["score"], 4)} for r in results],
        })

    ai_scores = [m["ai_score"] for m in per_model]
    ai_likelihood = round(aggregate({m["name"]: m["ai_score"] for m in per_model}, RULE), 4)
    models_agree = all(s >= 0.5 for s in ai_scores) or all(s < 0.5 for s in ai_scores)

    # ---- C2PA provenance (signed manifest, if any) ----
    mime = file.content_type or Image.MIME.get(fmt, "image/jpeg")
    c2pa = verify_c2pa(raw, mime)  # original bytes: re-encoding would break the hash binding

    # Signed claims outrank the ML guess; ML is the fallback.
    raiw = classify_raiw(raw, "." + (fmt or "png").lower())  # optional pixel classifier
    final = combine(c2pa, ai_likelihood, AI_THRESHOLD, raiw)
    verdict = final["verdict"]
    prediction = {
        "ai_generated": "AI-generated", "real": "Real",
        "ai_likely": "Likely AI-generated (signed by AI vendor)",
        "likely_authentic": "Authentic (signed)",
        "suspicious": "Suspicious (invalid signature)",
        "conflict": "Conflicting evidence",
    }[verdict]

    # ---- classical forensics ----
    ela_b64, ela_mean, ela_std = make_ela(rgb)
    exif = read_exif(img)

    obs = []
    if not exif:
        obs.append(
            "No EXIF metadata found. Common for AI-generated, screenshot or "
            "re-shared images, but not proof of manipulation."
        )
    else:
        software = exif.get("Software", "").lower()
        if any(t in software for t in EDIT_TOOLS):
            obs.append(f"Software tag indicates an editing/generation tool: {exif['Software']}.")
        if "Make" in exif or "Model" in exif:
            obs.append(
                "Camera make/model present. Metadata can be copied or edited, "
                "so this is weak evidence of a genuine camera photo."
            )
    if fmt == "PNG":
        obs.append("PNG is lossless, so ELA is less informative than on JPEG.")
    if ela_mean < 1:
        obs.append(
            "Very low ELA response: the image was likely already heavily compressed "
            "(e.g. sent through a messaging app), so ELA is not informative here."
        )
    elif ela_std > 12:
        obs.append(
            "ELA shows strongly uneven error levels, which can indicate regions "
            "with different compression history (possible splicing)."
        )
    else:
        obs.append("ELA error levels are relatively uniform across the image.")
    obs.append("Model output is probabilistic: treat it as an indicator, not conclusive evidence.")

    return {
        "verdict": verdict,
        "prediction": prediction,
        "ai_likelihood": round(ai_likelihood, 4),
        "models_agree": models_agree,
        "threshold": AI_THRESHOLD,
        "rule": RULE,
        "models": per_model,
        "c2pa": c2pa,
        "raiw": raiw,
        "verdict_basis": final["basis"],
        "verdict_note": final["note"],
        "ela_image": ela_b64,
        "properties": {
            "filename": file.filename,
            "format": fmt,
            "width": size[0],
            "height": size[1],
            "mode": mode,
            "file_size_kb": round(len(raw) / 1024, 1),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "ela_mean": round(ela_mean, 2),
            "ela_std": round(ela_std, 2),
        },
        "exif": exif,
        "observations": obs,
    }
