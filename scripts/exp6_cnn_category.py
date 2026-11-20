"""Exp 6 (category level): frozen MobileNetV2 embeddings + LogReg head, leave-one-pack-out. DEV, not held-out."""
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut

from src.vision.embedder import embed_batch

lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
cm = pd.read_csv("data/category_map.csv", dtype=str).fillna("")
cm = cm[cm["final"].str.strip() != ""][["strip_id", "final"]]
is_front = (lab["side"] == "front") | ((lab["side"] == "bottle") & lab["id"].str.endswith("-front"))
df = lab[is_front].merge(cm, on="strip_id").reset_index(drop=True)
print("front images:", len(df), "packs:", df["strip_id"].nunique())

cache = "results/front_embeddings.npz"
if os.path.exists(cache):
    X = np.load(cache)["X"]
else:
    imgs = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in df["image_path"]]
    X = np.asarray(embed_batch(imgs))
    os.makedirs("results", exist_ok=True)
    np.savez(cache, X=X)
print("embeddings:", X.shape)

y = df["final"].str.strip().values
g = df["strip_id"].values
classes = sorted(set(y))
proba = np.zeros((len(y), len(classes)))
for tr, te in LeaveOneGroupOut().split(X, y, g):
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=42).fit(X[tr], y[tr])
    for j, c in enumerate(clf.classes_):
        proba[te, classes.index(c)] = clf.predict_proba(X[te])[:, j]

rows = []
for sid in sorted(set(g)):
    m = g == sid
    p = proba[m].mean(axis=0)
    rows.append({"strip_id": sid, "true": y[m][0], "pred": classes[int(p.argmax())],
                 "conf": round(float(p.max()), 3)})
r = pd.DataFrame(rows)
r.to_csv("results/exp6_cnn_pack_predictions.csv", index=False)
acc = (r["true"] == r["pred"]).mean()
f1 = f1_score(r["true"], r["pred"], labels=classes, average="macro", zero_division=0)
rec = recall_score(r["true"], r["pred"], labels=classes, average=None, zero_division=0)
pc = pd.DataFrame({"category": classes, "recall": rec.round(3),
                   "n_packs": [int((r["true"] == c).sum()) for c in classes]})
pc.to_csv("results/exp6_cnn_per_class.csv", index=False)
print(f"\npack-level accuracy {acc:.3f}, macro-F1 {f1:.3f}, n={len(r)}  (chance ~0.20, majority 0.27)")
print(pc.to_string(index=False))
print("\nwrong packs:\n", r[r["true"] != r["pred"]].to_string(index=False))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = pc.set_index("category")["recall"].plot.barh(figsize=(7, 4))
    ax.set_xlabel("pack-level recall (leave-one-pack-out, dev, not held-out)")
    plt.tight_layout()
    plt.savefig("results/exp6_cnn_per_class.png", dpi=150)
except ImportError:
    print("pip install matplotlib for the PNG")
