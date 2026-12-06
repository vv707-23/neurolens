---
title: Neurolens
emoji: 🧠
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Neurolens – brain MRI classification (research preview)

**Not for medical use.** Educational demo; not a medical device.

FastAPI backend (`server.py`, `engine.py`) + hand-written front end (`static/`).
Upload an MRI slice → predicted class, confidence for all four classes, Grad-CAM overlay with
intensity legend, and a model-specification table.

## Run locally
```bash
pip install -r requirements.txt
python server.py            # http://localhost:7860
```

## Class order (check this!)
Default `glioma, meningioma, notumor, pituitary` (alphabetical, as Keras sorts folders).
Different training order → set `CLASS_NAMES="a,b,c,d"` or edit `engine.py`.

## Optional: show evaluation metrics in the spec table
Add `metrics.json` next to `server.py`, e.g.
`{"Test accuracy": "98.1%", "Macro F1": "0.98", "Test images": "1,311"}`

## Deploy
**Hugging Face Spaces (free, easiest):** New Space → SDK *Docker* → push this folder.
The model is >10 MB, so use Git LFS first: `git lfs install && git lfs track "*.keras"`.

**Render / Railway / Fly / Cloud Run / any VM:**
`docker build -t neurolens . && docker run -p 7860:7860 neurolens`
(Set the platform's port to 7860, or pass `-e PORT=...`. TensorFlow needs ~1.5 GB RAM.)

Health check: `GET /healthz`.
