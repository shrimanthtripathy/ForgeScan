# Lovable prompt (replace YOUR_API_URL with your Hugging Face Space URL)

Build a professional dark-themed digital forensics web app called "ForgeScan – AI Image Forgery Detection" (navy and cyan accents, shield icon in the navbar).

Pages: Home (hero, features, how it works), Analyze, Results Dashboard, About/Methodology.

Analyze page: drag-and-drop image upload (JPG, PNG, WEBP, max 10 MB) with image preview, file validation, an Analyze button with a loading state, and clear error messages.

On Analyze, send the image as multipart/form-data (field name "file") to `POST YOUR_API_URL/analyze`. Keep the API URL in one config constant. The JSON response contains:
- prediction (string), confidence (0-1)
- ela_image (base64 PNG, no data-URI prefix)
- properties: filename, format, width, height, mode, file_size_kb, sha256, ela_mean, ela_std
- exif: key-value object (may be empty)
- observations: array of strings
- raw_scores: array of {label, score}
- model: string

Results Dashboard: verdict badge (green for "Authentic", red for "Manipulated / AI-generated"), confidence gauge, original image beside the ELA heatmap, properties table (with SHA-256), EXIF table (show "No EXIF metadata found" if empty), list of forensic observations, raw model scores as bars, and a "Download Report" button that exports the results as a printable report. Add a disclaimer that results are indicative, not conclusive.

About page: explain ELA, EXIF analysis, hashing, the ViT classifier, and the limitations of the detector.

Responsive layout, shadcn/ui components, smooth loading states.
