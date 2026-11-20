"""REAL second front photos vs stored fronts, at several center crops. DEV, small n.
Name files data/extra/<strip_id>_<anything>.jpg  e.g. data/extra/r016_a.jpg"""
import glob, os, re
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from src.vision.embedder import embed_batch
from src.vision.front import _l2, front_images

df = front_images("data/labels.csv"); sids = list(df["strip_id"])
stored = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in df["image_path"]]
FR = (1.0, 0.8, 0.6, 0.4)
crop = lambda im, f: im.crop((int(im.width*(1-f)/2), int(im.height*(1-f)/2),
                              im.width - int(im.width*(1-f)/2), im.height - int(im.height*(1-f)/2)))
S = {f: _l2(embed_batch([crop(im, f) for im in stored])) for f in FR}
rows = []
for p in sorted(glob.glob("data/extra/*.jpg")):
    m = re.match(r"(r\d+|b\d+)_", os.path.basename(p))
    if not m or m.group(1) not in sids:
        continue
    sid = m.group(1); own = sids.index(sid)
    q = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    for f in FR:
        cos = S[f] @ _l2(embed_batch([crop(q, f)]))[0]
        rank = 1 + sum(1 for i, s in enumerate(cos) if i != own and s >= cos[own])
        rows.append(dict(file=os.path.basename(p), pack=sid, crop=f, rank=rank,
                         own=round(float(cos[own]), 2), best_other=round(float(max(c for i, c in enumerate(cos) if i != own)), 2)))
r = pd.DataFrame(rows)
if r.empty:
    raise SystemExit("no files named data/extra/<strip_id>_*.jpg")
r.to_csv("results/front_extra_eval.csv", index=False)
print(r.to_string(index=False))
print("\nper crop (chance top-1 = 1/%d):" % len(sids))
print(r.groupby("crop").agg(n=("rank", "size"), top1=("rank", lambda x: int((x == 1).sum())),
                            top3=("rank", lambda x: int((x <= 3).sum())), median_rank=("rank", "median")).to_string())
