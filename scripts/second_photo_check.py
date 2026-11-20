"""REAL second photos of a known pack vs both branches. DEV: the pack is in the dictionary/reference set.
usage: python -m scripts.second_photo_check r016 data/extra/a.jpg data/extra/b.jpg"""
import sys

import numpy as np
import yaml
from PIL import Image, ImageOps

from src.vision.embedder import embed_batch
from src.vision.front import _l2, softmax_scores
from src.pipeline import load_resources
from src.text.text_final import run_text_final

sid, paths = sys.argv[1], sys.argv[2:]
cfg = yaml.safe_load(open("config.yaml"))
res = load_resources(cfg)
X, sids = res["front_ref"]
assert sid in sids, f"{sid} has no stored front reference"
print("pack", sid, res["sid_disp"].get(sid), "| category label:", res["sid_cat"].get(sid))
for p in paths:
    img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    q = _l2(embed_batch([img]))[0]
    cos = X @ q
    own = max(c for c, s in zip(cos, sids) if s == sid)
    oth = max(c for c, s in zip(cos, sids) if s != sid)
    print(f"\n== {p}\nfront: cosine to own stored photo {own:.2f}, best other pack {oth:.2f}")
    for T in (0.05, 0.07, 0.1):
        pr = softmax_scores(q, res["front_ref"], T)
        rank = 1 + sum(v > pr[sid] for k, v in pr.items() if k != sid)
        print(f"   T={T}: prob of own pack {pr[sid]:.3f}, rank {rank}, top prob {max(pr.values()):.3f}")
    out = run_text_final(np.asarray(img.convert("L")), cfg, res["brand_names"], res["index"])
    sc = {res["brand_names"][n]: s for n, s in out["scores"].items()}
    top3 = [(res["sid_disp"].get(s, s), round(v, 2)) for s, v in sorted(sc.items(), key=lambda x: -x[1])[:3]]
    print("text: own-brand score", round(sc.get(sid, 0.0), 2), "| top3", top3, "| best rotation",
          out["best_rotation"], "| ingredients", [i["ingredient"] for i in out["ingredients"]], f"| {out['seconds']}s")
