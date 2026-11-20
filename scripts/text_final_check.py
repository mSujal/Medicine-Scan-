"""Check of the frozen text branch (real run_text_final) on all back/bottle images.
DEV, closed set, dictionary contains eval packs: optimistic. Not held-out."""
import os
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps

from src.core.B2_names import load_brand_names
from src.core.B3_composition import build_ingredient_index, canonical
from src.text.text_final import run_text_final

cfg = yaml.safe_load(open("config.yaml"))
brand_names = load_brand_names("data/products.csv")
sid2brand = {v: k for k, v in brand_names.items()}
index = build_ingredient_index("data/products.csv")
prod = pd.read_csv("data/products.csv", dtype=str).fillna("").set_index("strip_id")
lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
lab = lab[(lab["side"] != "front") & lab["strip_id"].isin(sid2brand)].reset_index(drop=True)


def load(p):
    return np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("L"))


def run(i):
    return run_text_final(load(lab.iloc[i].image_path), cfg, brand_names, index)


with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1)) as ex:
    res = list(ex.map(run, range(len(lab))))

rows = []
for (_, row), r in zip(lab.iterrows(), res):
    true = sid2brand[row.strip_id]
    sc = r["scores"]
    ts = sc.get(true, 0.0)
    rank = 1 + sum(1 for n, s in sc.items() if n != true and s >= ts)
    ranked = sorted(sc.items(), key=lambda x: -x[1])
    top, top_s = ranked[0] if ranked else (None, 0.0)
    margin = top_s - (ranked[1][1] if len(ranked) > 1 else 0.0)
    conf = top_s >= cfg["decision"]["min_score"] and margin >= cfg["decision"]["min_margin"]
    ext = {e["ingredient"] for e in r["ingredients"]}
    gt = {canonical(i) for i in prod.loc[row.strip_id, "ingredients"].split("|")
          if i.strip() and "todo" not in i.lower()}
    rows.append(dict(strip_id=row.strip_id, form="bottle" if row.strip_id.startswith("b") else "strip",
                     brand=true, true_score=round(ts, 2), rank=rank, top=top, top_score=round(top_s, 2),
                     margin=round(margin, 2), hit=int(rank == 1 and ts >= 0.75), confident=int(conf),
                     confident_wrong=int(conf and top != true), ing_found=len(gt & ext),
                     ing_total=len(gt), ing_extra=len(ext - gt), n_rot=r["rotations_used"]))
df = pd.DataFrame(rows)
df.to_csv("results/text_final_per_image.csv", index=False)
print(df.to_string(index=False))
print()
print(df.groupby("form")[["hit", "confident", "confident_wrong", "ing_found", "ing_total",
                          "ing_extra", "n_rot"]].agg({"hit": "sum", "confident": "sum",
      "confident_wrong": "sum", "ing_found": "sum", "ing_total": "sum", "ing_extra": "sum",
      "n_rot": "mean"}).to_string())
print("\nlatency, sequential, laptop CPU, first 4 images:")
for i in range(4):
    r = run(i)
    print(lab.iloc[i].strip_id, f"{r['seconds']}s", "rotations", r["rotations_used"])
