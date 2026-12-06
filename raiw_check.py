"""Pixel source classifier: wiltodelta/raiw-source-classify via the `remove-ai-watermarks` package.

Needs Python 3.11-3.14 and:  pip install -r requirements-raiw.txt
API (package v0.83): classify_source(path_or_PIL_image) -> SourceClassification with
  .label  one of openai|google|bytedance|flux|stable_diffusion|meta|midjourney|ideogram|firefly|xai|unknown
  .synthetic_detected / .synthetic_probability   (AI vs not)
  .confidence, .reason ('classified'|'abstained'|'feature_unavailable')
It only gives a POSITIVE signal: 'unknown' means "cannot attribute", NOT "real photo".
Never raises; if the package is missing the app just reports raiw as unavailable.
"""
import os
import tempfile
from pathlib import Path

try:
    from remove_ai_watermarks.source_classify import classify_source
    _IMPORT_ERROR = None
except Exception as exc:  # not installed / unsupported Python / missing extras
    classify_source = None
    _IMPORT_ERROR = str(exc)


def classify_raiw(raw: bytes, suffix: str = ".png") -> dict:
    if classify_source is None:
        return {"available": False, "label": None, "provider": None,
                "note": f"raiw not installed: {_IMPORT_ERROR}"}
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(raw)
            path = Path(f.name)
        r = classify_source(path)
        provider = None if r.label == "unknown" else r.label
        ai = bool(r.synthetic_detected) or provider is not None
        return {"available": True,
                "label": "ai" if ai else "unknown",       # never "human": see module docstring
                "provider": provider,
                "synthetic_probability": round(float(r.synthetic_probability), 4),
                "confidence": round(float(r.confidence), 4),
                "reason": r.reason}
    except Exception as exc:
        return {"available": False, "label": None, "provider": None, "note": f"raiw failed: {str(exc)[:200]}"}
    finally:
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass
