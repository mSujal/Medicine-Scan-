"""Offline: which extra OCR passes help ingredients? Uses results/ocr_variants_cache.json, no OCR run.
DEV packs, dictionary contains eval packs: optimistic. Not held-out."""
import json

import pandas as pd

from src.core.B2_names import load_brand_names
from src.core.B3_composition import build_ingredient_index, canonical, extract_composition
from src.preprocess.ocr_multi import ROT_ORDER, text_scores

brand_names = load_brand_names("data/products.csv")
sid2brand = {v: k for k, v in brand_names.items()}
names = list(brand_names)
index = build_ingredient_index("data/products.csv")
prod = pd.read_csv("data/products.csv", dtype=str).fillna("").set_index("strip_id")
lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
lab = lab[(lab["side"] != "front") & lab["strip_id"].isin(sid2brand)].reset_index(drop=True)
cache = json.load(open("results/ocr_variants_cache.json"))


def best_rot(texts):
    top = {k: max(text_scores(texts[k], names).values(), default=0.0) for k in ROT_ORDER}
    return max(ROT_ORDER, key=lambda k: top[k])  # ties go to the earlier rotation


# (texts used for ingredients, extra OCR calls beyond the CLAHE psm11 brand pass)
P = {
    "clahe only (no extra pass)": (lambda c, b: c["clahe_p11"], 0),
    "+ gray p11 at best rotation": (lambda c, b: c["clahe_p11"] + [c["gray_p11"][b]], 1),
    "+ gray p11 all 4 rotations": (lambda c, b: c["clahe_p11"] + c["gray_p11"], 4),
    "gray p11 all 4 (alone)": (lambda c, b: c["gray_p11"], 4),
    "+ gray p11 and p6, all 4": (lambda c, b: c["clahe_p11"] + c["gray_p11"] + c["gray_p6"], 8),
}
rows = []
for name, (fn, extra) in P.items():
    for form in ("strip", "bottle"):
        f = t = x = 0
        for _, r in lab.iterrows():
            if r.strip_id.startswith("b") != (form == "bottle"):
                continue
            c = cache[r.image_path]
            ext = {e["ingredient"] for e in extract_composition("\n".join(fn(c, best_rot(c["clahe_p11"]))), index)}
            gt = {canonical(i) for i in prod.loc[r.strip_id, "ingredients"].split("|")
                  if i.strip() and "todo" not in i.lower()}
            f += len(gt & ext); t += len(gt); x += len(ext - gt)
        rows.append(dict(policy=name, form=form, ing_found=f, ing_total=t, ing_extra=x, extra_ocr_calls=extra))
df = pd.DataFrame(rows)
df.to_csv("results/ing_policy_check.csv", index=False)
print(df.to_string(index=False))
