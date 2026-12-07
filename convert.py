"""
STEP 1 of 2 (head weights) – run this in the SAME Python environment where your app already works.

    python convert.py final_brain_tumor_focal_compat.keras

It writes:
  docs/head.json          the final Dense layer's weights + a self-test reference (tiny file)
Then export the backbone to ONNX in Google Colab (see colab_export.md).
"""
import json
import pathlib
import sys

import numpy as np
import keras

HERE = pathlib.Path(__file__).resolve().parent
src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "final_brain_tumor_focal_compat.keras")
if not src.exists():
    sys.exit(f"Model file not found: {src}\nUsage: python convert.py path\\to\\model.keras")

model = keras.models.load_model(str(src), compile=False)
backbone = next(l for l in model.layers if "efficientnet" in l.name.lower())
dense = model.layers[-1]
W, b = dense.get_weights()
assert W.shape[0] == 1280, f"unexpected head shape {W.shape}"

# Deterministic self-test image (the web page rebuilds exactly the same pixels).
h, w, c = np.meshgrid(np.arange(224), np.arange(224), np.arange(3), indexing="ij")
x = ((h * 31 + w * 17 + c * 53) % 256).astype("float32")[None]
feat = np.asarray(backbone(x, training=False))
logits = feat.mean(axis=(1, 2)) @ W + b
logits -= logits.max()
probs = (np.exp(logits) / np.exp(logits).sum())[0]
ref = np.asarray(model(x, training=False))[0]
print("max |manual - model| =", float(np.abs(probs - ref).max()))

out = HERE / "docs"
out.mkdir(exist_ok=True)
(out / "head.json").write_text(json.dumps({
    "W": np.round(W, 8).tolist(), "b": np.round(b, 8).tolist(),
    "params": int(model.count_params()),
    "selftest": {"expected": [float(v) for v in ref]},
}))
print("Wrote docs/head.json")

print("""
You only needed this step for head.json. (If you already ran it, don't run it again.)
NEXT: export the backbone to ONNX in Google Colab - see colab_export.md.
""")
