"""OCR variant check: gray vs CLAHE, psm 11 vs 6, 4 rotations merged, strips and bottles separately.
Brand score + the real B3 ingredient extraction. DEV, dictionary contains eval packs: optimistic."""
import os
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
import copy
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import pytesseract
import yaml
from PIL import Image, ImageOps

from src.preprocess.B0_upscale_sharpen import upscale
from src.core.B2_names import load_brand_names
from src.core.B3_composition import build_ingredient_index, canonical, extract_composition
from src.preprocess.ocr_multi import text_scores

THR = 0.75
cfg = yaml.safe_load(open("config.yaml"))
cfg_ns = copy.deepcopy(cfg)
cfg_ns.setdefault("upscale", {}).setdefault("sharpen", {})["enabled"] = False
brand_names = load_brand_names("data/products.csv")
sid2brand = {v: k for k, v in brand_names.items()}
names = list(brand_names)
index = build_ingredient_index("data/products.csv")
prod = pd.read_csv("data/products.csv", dtype=str).fillna("").set_index("strip_id")
lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
lab = lab[(lab["side"] != "front") & lab["strip_id"].isin(sid2brand)].reset_index(drop=True)
lab["form"] = np.where(lab["strip_id"].str.startswith("b"), "bottle", "strip")
print("images:", len(lab), lab["form"].value_counts().to_dict())


def job(i):
    row = lab.iloc[i]
    img = np.asarray(ImageOps.exif_transpose(Image.open(row.image_path)).convert("L"))
    base = upscale(img, cfg_ns)
    grays = {"gray": base, "clahe": cv2.createCLAHE(2.5, (8, 8)).apply(base)}
    out = {}
    for kind, g in grays.items():
        for psm in (11, 6):
            out[f"{kind}_p{psm}"] = [
                pytesseract.image_to_string(np.ascontiguousarray(np.rot90(g, k)), lang="eng",
                                            config=f"--psm {psm}") for k in range(4)]
    return out


with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1)) as ex:
    texts = list(ex.map(job, range(len(lab))))
os.makedirs("results", exist_ok=True)
json.dump({lab.iloc[i].image_path: texts[i] for i in range(len(lab))},
          open("results/ocr_variants_cache.json", "w"))

rows = []
for v in sorted(texts[0]):
    for form in ("strip", "bottle"):
        n = hit = wrong = ih = it = extra = 0
        for i, row in lab.iterrows():
            if row.form != form:
                continue
            tx = texts[i][v]
            sc = {}
            for t in tx:
                for nm, s in text_scores(t, names).items():
                    sc[nm] = max(s, sc.get(nm, 0.0))
            true = sid2brand[row.strip_id]
            ts = sc.get(true, 0.0)
            rank = 1 + sum(1 for nm, s in sc.items() if nm != true and s >= ts)
            top, top_s = max(sc.items(), key=lambda x: x[1]) if sc else (None, 0.0)
            n += 1
            hit += int(rank == 1 and ts >= THR)
            wrong += int(top_s >= THR and top != true)
            ext = {x["ingredient"] for x in extract_composition("\n".join(tx), index)}
            gt = {canonical(x) for x in prod.loc[row.strip_id, "ingredients"].split("|")
                  if x.strip() and "todo" not in x.lower()}
            ih += len(gt & ext)
            it += len(gt)
            extra += len(ext - gt)
        rows.append(dict(variant=v, form=form, n_images=n, brand_hit=hit, wrong_confident=wrong,
                         ing_found=ih, ing_total=it, ing_extra=extra))
df = pd.DataFrame(rows)
df.to_csv("results/ocr_variants_check.csv", index=False)
print(df.to_string(index=False))
print("saved results/ocr_variants_check.csv and results/ocr_variants_cache.json")
