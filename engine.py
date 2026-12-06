"""Model loading, inference and Grad-CAM for the Neurolens demo."""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
IMG_SIZE = (224, 224)

# Order MUST match the training label indices (Keras sorts folder names alphabetically).
# Override with:  CLASS_NAMES="glioma,meningioma,notumor,pituitary"
CLASS_KEYS = [c.strip() for c in os.environ.get(
    "CLASS_NAMES", "glioma,meningioma,notumor,pituitary").split(",")]
LABELS = {"glioma": "Glioma", "meningioma": "Meningioma",
          "notumor": "No tumour", "pituitary": "Pituitary tumour"}
BLURBS = {
    "glioma": "Pattern consistent with a tumour of glial origin.",
    "meningioma": "Pattern consistent with a tumour of the meninges.",
    "notumor": "No tumour pattern identified by the model.",
    "pituitary": "Pattern consistent with a tumour in the pituitary region.",
}

# Single source of truth for the heat-map colours (the UI legend is built from this too).
COLORMAP = [(0.00, (18, 24, 89)), (0.25, (31, 143, 168)), (0.50, (95, 191, 114)),
            (0.75, (242, 194, 48)), (1.00, (215, 38, 30))]


def _build_lut() -> np.ndarray:
    t = np.linspace(0, 1, 256)
    xs = [s[0] for s in COLORMAP]
    lut = np.zeros((256, 3), np.uint8)
    for c in range(3):
        lut[:, c] = np.interp(t, xs, [s[1][c] for s in COLORMAP])
    return lut


LUT = _build_lut()


def data_url(img: Image.Image, fmt: str, **kw) -> str:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def render_overlay(cam: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """cam in [0,1] (any size) -> RGBA heat map at `size`; low activation is transparent."""
    c8 = (np.clip(cam, 0, 1) * 255).astype(np.uint8)
    c = np.asarray(Image.fromarray(c8).resize(size, Image.BICUBIC))
    rgb = LUT[c]
    alpha = ((c / 255.0) ** 1.1 * 235).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, alpha]))


def prepare_image(raw: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(raw))
    img.load()
    return ImageOps.exif_transpose(img).convert("RGB")


class Engine:
    def __init__(self) -> None:
        import keras
        import tensorflow as tf
        from keras import ops

        self.keras, self.tf, self.ops = keras, tf, ops
        self.model, self.model_path = self._load()
        self.backbone = next(l for l in self.model.layers if "efficientnet" in l.name.lower())
        self.dense = self.model.layers[-1]
        self.lock = threading.Lock()
        self._self_check()
        self.spec = self._build_spec()

    # ------------------------------------------------------------------ loading
    def _load(self):
        env = os.environ.get("MODEL_PATH")
        cands = [Path(env)] if env else [BASE / "final_brain_tumor_focal_compat.keras",
                                         BASE / "final_brain_tumor_focal.keras"]
        errors = []
        for p in cands:
            if not p.exists():
                continue
            try:
                return self.keras.models.load_model(str(p), compile=False), p
            except Exception as e:  # try the next candidate
                errors.append(f"{p.name}: {e}")
        raise RuntimeError("Could not load a model.\n" + "\n".join(errors))

    def _self_check(self) -> None:
        """The manual Grad-CAM forward pass must reproduce the model's own output."""
        x = np.random.RandomState(0).uniform(0, 255, (1, *IMG_SIZE, 3)).astype("float32")
        ref = np.asarray(self.model(x, training=False))[0]
        _, logits = self._forward(self.tf.convert_to_tensor(x))
        got = self.tf.nn.softmax(logits)[0].numpy()
        diff = float(np.abs(ref - got).max())
        print(f"[engine] grad-cam forward self-check max|diff| = {diff:.2e}")
        if diff > 1e-3:
            print("[engine] WARNING: manual forward pass differs from model output")

    def _forward(self, x):
        conv = self.backbone(x, training=False)            # (1, 7, 7, 1280)
        pooled = self.ops.mean(conv, axis=(1, 2))           # global average pooling
        logits = self.ops.matmul(pooled, self.dense.kernel) + self.dense.bias
        return conv, logits                                 # dropout is identity at inference

    # --------------------------------------------------------------- inference
    def predict(self, img: Image.Image) -> dict:
        t0 = time.perf_counter()
        tf = self.tf
        arr = np.asarray(img.resize(IMG_SIZE, Image.BILINEAR), dtype="float32")[None]
        with self.lock:
            x = tf.convert_to_tensor(arr)
            with tf.GradientTape() as tape:
                conv, logits = self._forward(x)
                tape.watch(conv)
                idx = int(tf.argmax(logits[0]))
                score = logits[0, idx]                      # logit, not softmax: avoids saturation
            grads = tape.gradient(score, conv)
            probs = tf.nn.softmax(logits)[0].numpy()
            weights = tf.reduce_mean(grads, axis=(1, 2))[0].numpy()
            fmap = conv[0].numpy()

        cam = np.maximum(fmap @ weights, 0)
        cam = cam / cam.max() if cam.max() > 0 else cam

        disp = img.copy()
        disp.thumbnail((640, 640))
        order = np.argsort(probs)[::-1]
        key = CLASS_KEYS[idx]
        return {
            "predicted": {"key": key, "label": LABELS.get(key, key),
                          "description": BLURBS.get(key, ""), "confidence": float(probs[idx])},
            "probabilities": [{"key": CLASS_KEYS[i], "label": LABELS.get(CLASS_KEYS[i], CLASS_KEYS[i]),
                               "p": float(probs[i])} for i in order],
            "image": {"original": data_url(disp, "JPEG", quality=90),
                      "overlay": data_url(render_overlay(cam, disp.size), "PNG"),
                      "width": img.width, "height": img.height},
            "latency_ms": round((time.perf_counter() - t0) * 1000),
        }

    # -------------------------------------------------------------------- spec
    def _build_spec(self) -> dict:
        k, tf = self.keras, self.tf
        size_mb = self.model_path.stat().st_size / 1e6
        groups = [
            {"title": "Architecture", "rows": [
                ["Backbone", "EfficientNetB0"],
                ["Head", "Global avg pool · Dropout 0.3 · Dense 4"],
                ["Parameters", f"{self.model.count_params():,}"],
                ["Explainability", "Grad-CAM · top_activation (7×7×1280)"],
            ]},
            {"title": "Input", "rows": [
                ["Resolution", "224 × 224 px"],
                ["Channels", "RGB (3)"],
                ["Scaling", "0–255, rescaled inside backbone"],
            ]},
            {"title": "Output", "rows": [
                ["Classes", str(len(CLASS_KEYS))],
                ["Labels", ", ".join(LABELS.get(c, c) for c in CLASS_KEYS)],
                ["Activation", "Softmax"],
            ]},
            {"title": "Training", "rows": [
                ["Loss", "Sparse focal loss (γ = 2.0)"],
                ["Optimiser", "AdamW · wd 0.01 · final lr 2e-6"],
                ["Augmentation", "Rotation, flip, zoom"],
            ]},
            {"title": "Runtime", "rows": [
                ["Framework", f"Keras {k.__version__} · TensorFlow {tf.__version__}"],
                ["File size", f"{size_mb:.1f} MB"],
                ["Last inference", "—"],
            ]},
        ]
        mpath = BASE / "metrics.json"
        if mpath.exists():  # optional: {"Test accuracy": "0.98", "Macro F1": "0.98", ...}
            m = json.loads(mpath.read_text())
            groups.insert(4, {"title": "Evaluation", "rows": [[a, str(b)] for a, b in m.items()]})
        return {
            "groups": groups,
            "colormap": [[p, list(c)] for p, c in COLORMAP],
            "classes": [{"key": c, "label": LABELS.get(c, c)} for c in CLASS_KEYS],
        }
