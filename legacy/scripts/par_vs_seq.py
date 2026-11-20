"""Parallel vs sequential text branch: same answers? how much faster? DEV, laptop CPU, run one at a time."""
import time
import numpy as np, pandas as pd, yaml
from PIL import Image, ImageOps
from src.B2_names import load_brand_names
from src.B3_composition import build_ingredient_index
import src.text_final as par, src.text_final_seq as seq

cfg = yaml.safe_load(open("config.yaml"))
bn = load_brand_names("data/products.csv"); idx = build_ingredient_index("data/products.csv")
lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
rows = lab[lab.side == "back"].iloc[[0, 1, 2, 4, 9, 15]]
for _, r in rows.iterrows():
    img = np.asarray(ImageOps.exif_transpose(Image.open(r.image_path)).convert("L"))
    o = []
    for m in (seq, par):
        t0 = time.perf_counter(); out = m.run_text_final(img, cfg, bn, idx)
        top = max(out["scores"].items(), key=lambda x: x[1], default=(None, 0))
        o.append((round(time.perf_counter() - t0, 1), top[0], round(top[1], 2),
                  sorted(i["ingredient"] for i in out["ingredients"])))
    same = o[0][1:] == o[1][1:]
    print(r.strip_id, f"seq {o[0][0]}s | par {o[1][0]}s | same answer: {same}", "" if same else f"\n   seq {o[0][1:]}\n   par {o[1][1:]}")
