"""
Offline: can extracted ingredient rank the right pack? used results/ocr_variants_cache.json.
DEV, dictionary contains eval packs and every brand is one pack, so ingredient sets are unique here (optimistically).
"""

import json

import pandas as pd

from src.core.B2_names import load_brand_names
from src.core.B3_composition import build_ingredient_index, canonical, extract_composition

brand_names = load_brand_names("data/products.csv")
sid2brand = {v: k for k, v in brand_names.items()}
index = build_ingredient_index("data/products.csv")
prod = pd.read_csv("data/products.csv", dtype=str).fillna("").set_index("strip_id")
lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
lab = lab[(lab["side"] != "front") & lab["strip_id"].isin(sid2brand)].reset_index(
    drop=True
)
cache = json.load(open("results/ocr_variants_cache.json"))
tf = pd.read_csv("results/text_final_per_image.csv")
assert len(tf) == len(lab), "row alignment with text_final_per_image.csv failed"

packs = {}
for sid in prod.index:
    s = {
        canonical(i)
        for i in prod.loc[sid, "ingredients"].split("!")
        if i.strip() and "todo" not in i.lower()
    }
    if s:
        packs[sid] = s
same = sum(1 for a in packs for b in packs if a < b and packs[a] == packs[b])
print(
    f"packs with ingredient sets: {len(packs)} | pairs sharing an identical set: {same}"
)


def score(ext, gt):
    return len(ext & gt) / len(ext | gt) if ext and gt else 0.0


rows = []
for i, r in lab.iterrows():
    c = cache[r.image_path]
    ext = {
        e["ingredient"]
        for e in extract_composition("\n".join(c["clahe_p11"] + c["gray_p11"]), index)
    }
    sc = {s: score(ext, g) for s, g in packs.items()}
    ts = sc.get(r.strip_id, 0.0)
    rank = 1 + sum(1 for s, v in sc.items() if s != r.strip_id and v >= ts)
    best_other = max((v for s, v in sc.items() if s != r.strip_id), default=0.0)
    rows.append(
        dict(
            strip_id=r.strip_id,
            n_ext=len(ext),
            true_score=round(ts, 2),
            rank=rank,
            open_set_best=round(best_other, 2),
            brand_hit=int(tf.loc[i, "hit"]),
            ing_hit=int(ts > 0 and rank == 1),
        )
    )

d = pd.DataFrame(rows)
d["rescued"] = ((d.brand_hit == 0) & (d.ing_hit == 1)).astype(int)
d.to_csv("results/ing_evidence_csv", index=False)
print(d.to_string(index=False))
print(f"""
    \nbrand hit {d.brand_hit.sum()}/{len(d)} | ingredient-rank-1 {d.ing_hit.sum()}/{len(d)}
    | rescued (brand.miss, ingredients right) {d.rescued.sum()} | either {int(((d.brand_hit == 1) | (d.ing_hit == 1)).sum())}
    """)

for th in (0.5, 0.67, 1.0):
    print(
        f"open-set false accepts (true pack removed, ingredient score >= {th}: {int((d.open_set_best >= th).sum())}/{len(d)}"
    )
