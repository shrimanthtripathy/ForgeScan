"""Quick test: python test_api.py path/to/image.jpg [api_url]"""
import base64
import sys

import requests

path = sys.argv[1]
api = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:7860"

with open(path, "rb") as f:
    r = requests.post(f"{api}/analyze", files={"file": (path, f)}, timeout=120)
r.raise_for_status()
data = r.json()

with open("ela_output.png", "wb") as out:
    out.write(base64.b64decode(data.pop("ela_image")))

print("Verdict    :", data["prediction"])
print("AI likelihood:", data["ai_likelihood"], "| detectors agree:", data["models_agree"])
for m in data["models"]:
    print("  -", m["name"], "AI score:", m["ai_score"])
print("Properties :", data["properties"])
print("EXIF tags  :", len(data["exif"]))
for o in data["observations"]:
    print(" -", o)
print("ELA heatmap saved to ela_output.png")
