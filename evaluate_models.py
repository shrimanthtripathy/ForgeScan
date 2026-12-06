"""Compare candidate detectors on YOUR OWN images and pick the best by data.

Usage (from the project folder, venv active):
    python evaluate_models.py path/to/real_images path/to/ai_images

Put ~10+ real photos in one folder and ~10+ AI-generated images in another.
For every model it prints the AI score of each image and the accuracy.
"""
import glob
import os
import sys

from PIL import Image
from transformers import pipeline

CANDIDATES = [
    "umm-maybe/AI-image-detector",
    "Organika/sdxl-detector",
    "dima806/ai_vs_human_generated_image_detection",
]
SUSPECT_WORDS = ("artificial", "fake", "generated", "synthetic")


def is_suspect(label):
    l = label.lower()
    return l == "ai" or any(w in l for w in SUSPECT_WORDS)


def load_images(folder):
    files = []
    for ext in ("jpg", "jpeg", "png", "webp"):
        files += glob.glob(os.path.join(folder, f"*.{ext}"))
        files += glob.glob(os.path.join(folder, f"*.{ext.upper()}"))
    return sorted(set(files))


if len(sys.argv) != 3:
    sys.exit(__doc__)

real_files, ai_files = load_images(sys.argv[1]), load_images(sys.argv[2])
if not real_files or not ai_files:
    sys.exit("Need at least one image in each folder.")
print(f"{len(real_files)} real images, {len(ai_files)} AI images\n")

summary = []
for mid in CANDIDATES:
    print("=" * 70)
    print(mid)
    try:
        clf = pipeline("image-classification", model=mid)
    except Exception as exc:
        print("  could not load:", exc)
        continue
    correct = 0
    for truth, files in (("real", real_files), ("ai", ai_files)):
        for f in files:
            try:
                res = clf(Image.open(f).convert("RGB"))
            except Exception as exc:
                print("  skip", os.path.basename(f), exc)
                continue
            ai = sum(r["score"] for r in res if is_suspect(r["label"]))
            pred = "ai" if ai >= 0.5 else "real"
            ok = pred == truth
            correct += ok
            print(f"  {'OK ' if ok else 'BAD'} truth={truth:<4} AI-score={ai:5.2f}  {os.path.basename(f)}")
    total = len(real_files) + len(ai_files)
    summary.append((mid, correct, total))

print("\n" + "=" * 70 + "\nSUMMARY (accuracy at 0.5 threshold)")
for mid, c, t in summary:
    print(f"  {c}/{t} = {100 * c / t:.0f}%   {mid}")
