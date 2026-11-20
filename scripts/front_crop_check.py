"""Does center-cropping help REAL second-photo retrieval? n=1 pack: ANECDOTAL, dev.
usage: python -m scripts.front_crop_check r016 data/extra/a.jpg [more.jpg]"""
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.vision.embedder import embed_batch
from src.vision.front import _l2, front_images

sid, paths = sys.argv[1], sys.argv[2:]
df = front_images("data/labels.csv")
sids = list(df["strip_id"])
assert sid in sids, f"{sid} not in stored fronts"
own = sids.index(sid)
stored = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in df["image_path"]]
FR = (1.0, 0.8, 0.6, 0.4)


def crop(im, f):
    w, h = im.size
    dx, dy = int(w * (1 - f) / 2), int(h * (1 - f) / 2)
    return im.crop((dx, dy, w - dx, h - dy))


def hsv_hist(im):
    a = cv2.cvtColor(np.asarray(im.resize((256, 256))), cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([a], [0, 1], None, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten().astype(np.float32)


def rank(scores):  # ties count against us
    return 1 + sum(1 for i, s in enumerate(scores) if i != own and s >= scores[own])


S = {f: _l2(embed_batch([crop(im, f) for im in stored])) for f in FR}
H = {f: [hsv_hist(crop(im, f)) for im in stored] for f in FR}
for p in paths:
    q = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    print("\n==", p)
    for f in FR:
        cos = S[f] @ _l2(embed_batch([crop(q, f)]))[0]
        qh = hsv_hist(crop(q, f))
        hs = [cv2.compareHist(qh, h, cv2.HISTCMP_CORREL) for h in H[f]]
        oth = max(c for i, c in enumerate(cos) if i != own)
        print(f"crop {f:.1f}: CNN rank {rank(list(cos))}/{len(sids)} (own {cos[own]:.2f}, best other {oth:.2f})"
              f" | HSV-hist rank {rank(hs)}/{len(sids)} (own {hs[own]:.2f})")
