# Neurolens – in-browser version (free hosting)

Everything runs in the visitor's browser (ONNX Runtime Web). No server, no cost.

## One-time setup
1. Copy `convert.py`, `colab_export.md` and the `docs` folder into `C:\neurolens`.
2. `python convert.py final_brain_tumor_focal_compat.keras` -> creates `docs\head.json`
   (prints `max |manual - model| = ...`, a tiny number).
3. Follow `colab_export.md` -> `docs\model\backbone.onnx` (~16 MB).
4. Test locally:  `cd docs` then `python -m http.server 8000` -> http://localhost:8000
   The "Self-check" row in the specification must say **Passed**.

## Publish on GitHub Pages
    git add .
    git commit -m "Add in-browser version"
    git push origin main
Repo -> Settings -> Pages -> Deploy from a branch -> `main` / `/docs` -> Save.
Site: https://vv707-23.github.io/neurolens/

## Notes
- Class order: `CLASSES` at the top of `docs/app.js` (must match training order).
- Results can differ from the Python version by a few tenths of a percent (browser image resizing).
