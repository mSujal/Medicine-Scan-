"""Exp 7: TFLite of the FRONT EMBEDDER (frozen MobileNetV2, 1280-d) on LAPTOP CPU (not a phone). DEV.
Tesseract (OCR) is not TFLite and is not covered here. Memory = process RSS delta (approximate)."""
import os
import statistics
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps

from src.vision.embedder import _get_model, preprocess_for_embedder
from src.vision.front import front_images

os.makedirs("results", exist_ok=True)
model = _get_model()
df = front_images("data/labels.csv")
imgs = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in df["image_path"]]


def prep(im):
    a = np.asarray(preprocess_for_embedder(im), dtype=np.float32)
    return a[None] if a.ndim == 3 else a


X = [prep(im) for im in imgs]
print("input shape", X[0].shape, "| images", len(X))
ref = np.concatenate([np.asarray(model(x, training=False)) for x in X])


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024


def convert(quant):
    def mk(make):
        c = make()
        if quant:
            c.optimizations = [tf.lite.Optimize.DEFAULT]
        return c.convert()
    try:
        return mk(lambda: tf.lite.TFLiteConverter.from_keras_model(model))
    except Exception as e:
        print("from_keras_model failed:", type(e).__name__, "-> saved-model export")
        if not os.path.exists("results/_sm"):
            model.export("results/_sm")
        return mk(lambda: tf.lite.TFLiteConverter.from_saved_model("results/_sm"))


def run(interp, x):
    i, o = interp.get_input_details()[0], interp.get_output_details()[0]
    interp.set_tensor(i["index"], x)
    interp.invoke()
    return interp.get_tensor(o["index"])


def cos(a, b):
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


rows = []
t = []
for _ in range(5):
    model(X[0], training=False)
for k in range(30):
    t0 = time.perf_counter(); model(X[k % len(X)], training=False); t.append(1000 * (time.perf_counter() - t0))
rows.append(dict(variant="keras float32 (reference)", threads="tf default", size_kb=None,
                 latency_ms_median=round(statistics.median(t), 1), latency_ms_p95=round(sorted(t)[int(.95 * len(t)) - 1], 1),
                 rss_delta_mb=None, cos_vs_keras_min=1.0, cos_vs_keras_mean=1.0))
for name, quant in (("tflite float32", False), ("tflite dynamic-range int8 weights", True)):
    buf = convert(quant)
    for th in (1, 4):
        r0 = rss_mb()
        it = tf.lite.Interpreter(model_content=buf, num_threads=th)
        it.allocate_tensors()
        outs = [run(it, X[0])]
        r1 = rss_mb()
        for _ in range(5):
            run(it, X[0])
        t = []
        for k in range(30):
            t0 = time.perf_counter(); run(it, X[k % len(X)]); t.append(1000 * (time.perf_counter() - t0))
        outs = np.concatenate([run(it, x) for x in X])
        cs = [cos(a, b) for a, b in zip(outs, ref)]
        rows.append(dict(variant=name, threads=th, size_kb=round(len(buf) / 1024),
                         latency_ms_median=round(statistics.median(t), 1),
                         latency_ms_p95=round(sorted(t)[int(.95 * len(t)) - 1], 1),
                         rss_delta_mb=round(r1 - r0, 1), cos_vs_keras_min=round(min(cs), 4),
                         cos_vs_keras_mean=round(float(np.mean(cs)), 4)))
out = pd.DataFrame(rows)
out.to_csv("results/exp7_tflite.csv", index=False)
print("\n== exp 7: LAPTOP CPU, batch 1, front embedder only ==")
print(out.to_string(index=False))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o = out.dropna(subset=["size_kb"]).copy()
    o["label"] = o["variant"].str.replace("tflite ", "") + " t=" + o["threads"].astype(str)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    o.plot.barh(x="label", y="size_kb", ax=ax[0], legend=False); ax[0].set_xlabel("model size (KB)")
    o.plot.barh(x="label", y="latency_ms_median", ax=ax[1], legend=False); ax[1].set_xlabel("median latency (ms), laptop CPU")
    plt.tight_layout(); plt.savefig("results/exp7_tflite.png", dpi=150)
except ImportError:
    print("pip install matplotlib for the PNG")
