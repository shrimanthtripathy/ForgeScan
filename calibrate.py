"""Pick the best detector setup from YOUR labelled images and save it to config.json.

    python calibrate.py path/to/real_images path/to/ai_images

Use 20+ images per folder (more is better). Include the kinds of photos your users upload:
phone selfies, screenshots, WhatsApp-compressed JPEGs, and AI images from several generators.
app.py reads config.json automatically on the next start.
"""
import glob
import json
import os
import sys

from PIL import Image
from transformers import pipeline

from ensemble import select_best

CANDIDATES = [
    "umm-maybe/AI-image-detector",
    "Organika/sdxl-detector",
    "dima806/ai_vs_human_generated_image_detection",
    "s-gehring/detectra-openfake",                 # trained on OpenFake; skipped if it fails to load
    "Bombek1/ai-image-detector-siglip-dinov2",     # newer; may need custom loading, skipped if it fails
]
SUSPECT_WORDS = ("artificial", "fake", "generated", "synthetic")


def is_suspect(label):
    l = label.lower()
    return l == "ai" or any(w in l for w in SUSPECT_WORDS)


def images(folder):
    out = []
    for ext in ("jpg", "jpeg", "png", "webp"):
        out += glob.glob(os.path.join(folder, f"*.{ext}")) + glob.glob(os.path.join(folder, f"*.{ext.upper()}"))
    return sorted(set(out))


if len(sys.argv) != 3:
    sys.exit(__doc__)
real, ai = images(sys.argv[1]), images(sys.argv[2])
if len(real) < 5 or len(ai) < 5:
    sys.exit("Need at least 5 images in each folder (20+ recommended).")
files = real + ai
labels = [False] * len(real) + [True] * len(ai)

models = {}
for mid in CANDIDATES:
    try:
        models[mid] = pipeline("image-classification", model=mid)
    except Exception as exc:
        print("skip (could not load)", mid, exc)
if not models:
    sys.exit("No model could be loaded.")

rows = []
for f in files:
    row = {}
    img = Image.open(f).convert("RGB")
    for mid, clf in models.items():
        row[mid] = round(sum(r["score"] for r in clf(img) if is_suspect(r["label"])), 4)
    rows.append(row)
    print(("AI  " if f in ai else "REAL"), os.path.basename(f), row)

best, board = select_best(rows, labels, list(models))
print("\nTOP 8 SETUPS (balanced accuracy)")
for r in board[:8]:
    print(f"  {r['rule']:<45} thr={r['threshold']:.2f}  bal={r['balanced_acc']:.0%}  "
          f"AI caught={r['ai_recall']:.0%}  real kept={r['real_recall']:.0%}")

needed = list(models) if not best["rule"].startswith("model:") else [best["rule"][6:]]
cfg = {"models": needed, "rule": best["rule"], "threshold": best["threshold"],
       "evaluated_on": {"real": len(real), "ai": len(ai)},
       "balanced_accuracy": round(best["balanced_acc"], 4),
       "ai_recall": round(best["ai_recall"], 4), "real_recall": round(best["real_recall"], 4)}
json.dump(cfg, open("config.json", "w"), indent=2)
print("\nSaved config.json:", cfg)
