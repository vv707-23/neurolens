# STEP 2 – export the backbone to ONNX (Google Colab)

Open https://colab.research.google.com -> **New notebook**. Click the **folder icon** on the left,
then the **upload icon**, and upload `final_brain_tumor_focal_compat.keras`.
Paste each block below into its own cell and run them in order.

**Cell 1**
```
!pip install -q tf2onnx onnxruntime onnx onnxscript
```
(If Colab asks to restart the session, click *Restart session*, then continue with Cell 2.)

**Cell 2 – export**
```python
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras, numpy as np

m = keras.models.load_model("final_brain_tumor_focal_compat.keras", compile=False)
bb = next(l for l in m.layers if "efficientnet" in l.name.lower())
try:
    bb.export("backbone.onnx", format="onnx",
              input_signature=[keras.InputSpec(shape=(1, 224, 224, 3), dtype="float32")])
except Exception as e:
    print("fixed-size export failed, retrying without it:", e)
    bb.export("backbone.onnx", format="onnx")
print("exported")
```

**Cell 3 – check it matches your model**
```python
import onnxruntime as ort
s = ort.InferenceSession("backbone.onnx", providers=["CPUExecutionProvider"])
h, w, c = np.meshgrid(np.arange(224), np.arange(224), np.arange(3), indexing="ij")
x = ((h * 31 + w * 17 + c * 53) % 256).astype("float32")[None]
o = s.run(None, {s.get_inputs()[0].name: x})[0]
ref = np.asarray(bb(x, training=False))
print("output shape:", o.shape, "| max difference:", float(np.abs(o - ref).max()),
      "| file MB:", os.path.getsize("backbone.onnx") / 1e6)
```
Expected: shape `(1, 7, 7, 1280)` (or `(1, 1280, 7, 7)`, both work), difference below about 0.001, size ~16 MB.

**Cell 4 – download**
```python
from google.colab import files
files.download("backbone.onnx")
```

Put the downloaded file here:  `C:\neurolens\docs\model\backbone.onnx`  (create the `model` folder if needed).
