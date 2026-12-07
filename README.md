# Neurolens

A browser-based classifier for brain MRI slices. It assigns each image to one of four categories and shows a Grad-CAM overlay indicating the regions that most influenced the prediction.

**Live demo:** https://vv707-23.github.io/neurolens/

> **Not for medical use.** This project is an educational and research demonstration. It has not been clinically validated and must not be used for diagnosis, screening, treatment decisions, or any other medical purpose.

## Features

- Predicted class with confidence, plus probabilities for all four classes
- Grad-CAM heat map overlaid on the scan, with an adjustable opacity control and an intensity scale
- Model specification table covering architecture, input, output, training and runtime
- Runs entirely in the browser. Uploaded images are never sent to a server.

## Classes

| Index | Label            | Description                     |
|-------|------------------|---------------------------------|
| 0     | Glioma           | Tumour arising from glial cells |
| 1     | Meningioma       | Tumour arising from the meninges|
| 2     | No tumour        | No tumour pattern identified    |
| 3     | Pituitary tumour | Tumour in the pituitary region  |

The class order must match the order used during training. It is defined in `docs/app.js`.

## Model


|----------------|----------------|
| Backbone       | EfficientNetB0 |
| Head           | Global average pooling, dropout (0.3), dense layer with softmax (4 outputs) |
| Input          | 224 × 224 RGB |
| Loss           | Sparse focal loss (γ = 2.0) |
| Explainability | Grad-CAM on the final convolutional feature map (7 × 7 × 1280) |

## Repository structure

```
docs/                  Browser application served by GitHub Pages
  index.html           Page structure
  style.css            Styling
  core.js              Head computation, Grad-CAM, colour mapping
  app.js               Interface logic and model loading
  head.json            Final dense layer weights and self-test reference
  model/backbone.onnx  EfficientNetB0 backbone (ONNX)
server.py              Optional local server (FastAPI)
engine.py              Optional local inference engine (TensorFlow)
convert.py             Exports the head weights from the Keras model
colab_export.md        Steps for exporting the backbone to ONNX
```

## Running locally

The GitHub Pages version needs no installation. To preview it on your own machine:

```bash
cd docs
python -m http.server 8000
```

Then open http://localhost:8000.

To run the Python server instead:

```bash
pip install -r requirements.txt
python server.py
```

Then open http://localhost:7860.

## Regenerating the model files

1. Export the head weights:
   ```bash
   python convert.py final_brain_tumor_focal_compat.keras
   ```
2. Export the backbone to ONNX by following `colab_export.md`.
3. Place `backbone.onnx` in `docs/model/`.

## Verification

When the page loads, it runs a fixed test image through the model and compares the output with the reference result produced by the original Keras model. The result appears in the specification table as **Self-check**. A value of *Passed* confirms that the converted model matches the original.

## Limitations

- Predictions are probabilistic and can be wrong. Confidence reflects the model's output for this image, not clinical certainty.
- Grad-CAM indicates regions that influenced the prediction. It does not segment or localise disease.
- Performance is not established for other scanners, acquisition protocols, or patient populations.
- Inputs should be brain MRI slices. The model will still return one of the four classes for other images.

## Privacy

Images are processed locally in the browser. Do not upload images that contain personal identifiers.

## License

Add a license before sharing the project publicly.