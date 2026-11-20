"""Front branch: cosine retrieval against stored front embeddings (seen packs only)."""
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.vision.embedder import embed_batch


def _l2(x):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def front_images(labels_csv):
    lab = pd.read_csv(labels_csv, dtype=str).fillna("")
    m = (lab["side"] == "front") | ((lab["side"] == "bottle") & lab["id"].str.endswith("-front"))
    return lab[m].reset_index(drop=True)


def build_front_ref(labels_csv, out_npz):
    df = front_images(labels_csv)
    imgs = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in df["image_path"]]
    np.savez(out_npz, X=_l2(embed_batch(imgs)), strip_ids=np.array(df["strip_id"].tolist(), dtype="U16"))
    return len(df)


def load_front_ref(npz):
    d = np.load(npz, allow_pickle=False)
    return d["X"], [str(s) for s in d["strip_ids"]]


def softmax_scores(q, ref, T=0.05):
    X, sids = ref
    z = (X @ q) / T
    z = z - z.max()
    p = np.exp(z)
    p = p / p.sum()
    out = {}
    for s, v in zip(sids, p):
        out[s] = out.get(s, 0.0) + float(v)
    return out


def front_scores(img, ref, T=0.05):
    """img: PIL image. -> {strip_id: probability}"""
    q = _l2(embed_batch([img.convert("RGB")]))[0]
    return softmax_scores(q, ref, T)
