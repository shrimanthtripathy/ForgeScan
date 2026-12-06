---
title: ForgeScan API
emoji: 🕵️
sdk: docker
app_port: 7860
---

# ForgeScan API

AI-based image forgery detection web app: FastAPI backend + website (`index.html`) served from the same server.

- **ML models:** `umm-maybe/AI-image-detector` (ViT) and `Organika/sdxl-detector` (Swin), Hugging Face image classifiers; the app is configured to use only `Organika/sdxl-detector`, labelling an AI score of 0.5 or more as AI-generated (see `config.json`). The second model is licensed for non-commercial (educational) use.
- **Provenance:** C2PA / Content Credentials manifest verification (`c2pa_check.py`). A valid signed claim outranks the ML score; with no manifest the ML verdict is used. C2PA gives signed claims and evidence strength, not a probability.
- **Optional pixel classifier:** `wiltodelta/raiw-source-classify` via `pip install -r requirements-raiw.txt` (`raiw_check.py`, needs Python 3.11-3.14). If it flags an image as AI (naming a provider such as google), that decides the verdict. `unknown` does NOT mean real: the verdict then falls back to the ML detector.
- **Forensics:** Error Level Analysis (ELA), EXIF metadata, SHA-256 hash

## Run locally (VS Code terminal)

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
uvicorn app:app --reload --port 7860
```

Open http://localhost:7860/ for the website (API docs at /docs), or run `python test_api.py sample.jpg`.

## Pick the best detector setup from your own images

```bash
python calibrate.py path/to/real_images path/to/ai_images   # 20+ images per folder
```

It scores every model, tries every combining rule (each single model, mean, median, max) and threshold, ranks them by balanced accuracy (ties: fewest real photos wrongly flagged) and writes `config.json`. `app.py` loads it automatically on the next start; restart the server. Include phone selfies, screenshots, WhatsApp-compressed files and AI images from several generators, and keep a separate set of images for checking the result.

## Endpoint

`POST /analyze` (multipart form field `file`) returns JSON:
`verdict`, `prediction`, `ai_likelihood`, `models_agree`, `models` (per-detector scores), `c2pa`, `verdict_basis`, `verdict_note`, `ela_image` (base64 PNG), `properties`, `exif`, `observations`.

## Deploy

Create a Hugging Face Space (Docker SDK, public) and upload `app.py`, `c2pa_check.py`, `ensemble.py`, `config.json` (if you calibrated), `index.html`,
`requirements.txt`, `Dockerfile` and this `README.md`. The Space URL is the live website.
