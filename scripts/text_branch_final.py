"""Final text-branch eval: Tesseract, CLAHE, psm 11, 4 rotations with early exit.
DEV packs, closed set, dictionary contains the eval packs: optimistic. Not held-out."""
import os
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps
from rapidfuzz import fuzz

from src.core.B2_names import load_brand_names
from src.core.B3_composition import build_ingredient_index
from src.preprocess.ocr_multi import ROT_ORDER, ocr_rotation, prep_gray, scan, text_scores
from src.text.textbranch_multi import run_back_text_multi

THR = 0.75
cfg = yaml.safe_load(open("config.yaml"))
brand_names = load_brand_names("data/products.csv")
sid2brand = {v: k for k, v in brand_names.items()}
names_all = list(brand_names)
prod = pd.read_csv("data/products.csv", dtype=str).fillna("").set_index("strip_id")
lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
lab = lab[(lab["side"] != "front") & lab["strip_id"].isin(sid2brand)].reset_index(drop=True)
print("non-front images:", len(lab), "packs:", lab["strip_id"].nunique(), lab.groupby("side").size().to_dict())


def load(p):
    return np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("L"))


def ocr_all(row):
    gray = prep_gray(load(row.image_path), cfg)
    return [ocr_rotation(gray, k) for k in ROT_ORDER]


with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1)) as ex:
    texts = list(ex.map(ocr_all, lab.itertuples()))
print("OCR done:", len(texts), "images x", len(ROT_ORDER), "rotations")


def evaluate(drop_true=False, early=True):
    kw = {} if early else {"stop_score": 9.0}
    rows = []
    for row, tx in zip(lab.itertuples(), texts):
        true = sid2brand[row.strip_id]
        names = [n for n in names_all if not (drop_true and n == true)]
        sc, n = scan(iter(tx), names, **kw)
        ranked = sorted(sc.items(), key=lambda x: -x[1])
        top, top_s = ranked[0] if ranked else (None, 0.0)
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        t = sc.get(true, 0.0)
        rank = 1 + sum(1 for nm, s in sc.items() if nm != true and s >= t)  # ties count against
        rows.append(dict(strip_id=row.strip_id, brand=true, true_score=round(t, 2), rank=rank,
                         top=top, top_score=round(top_s, 2), margin=round(top_s - second, 2), n_rot=n))
    return pd.DataFrame(rows)


def report(df, label):
    h1 = ((df["rank"] == 1) & (df["true_score"] >= THR)).sum()
    h3 = ((df["rank"] <= 3) & (df["true_score"] >= THR)).sum()
    wr = ((df["top_score"] >= THR) & (df["top"] != df["brand"])).sum()
    print(f"{label}: top1 {h1}/{len(df)}  top3 {h3}/{len(df)}  wrong_confident {wr}  mean_rotations {df['n_rot'].mean():.2f}")


closed, closed_all, opened = evaluate(False), evaluate(False, early=False), evaluate(True)
print()
report(closed, "closed set, early exit   ")
report(closed_all, "closed set, all 4 rot    ")
os.makedirs("results", exist_ok=True)
closed.to_csv("results/text_branch_final_per_pack.csv", index=False)
print("\n== per pack (early exit) ==")
print(closed.to_string(index=False))

rows = []
for thr in (0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 1.0):
    for mg in (0.0, 0.1):
        a = (closed["top_score"] >= thr) & (closed["margin"] >= mg)
        ok = a & (closed["top"] == closed["brand"])
        fa = (opened["top_score"] >= thr) & (opened["margin"] >= mg)
        rows.append(dict(min_score=thr, min_margin=mg, closed_correct=int(ok.sum()),
                         closed_wrong=int((a & ~ok).sum()), closed_abstain=int((~a).sum()),
                         openset_false_accept=int(fa.sum()), n=len(closed)))
th = pd.DataFrame(rows)
th.to_csv("results/text_branch_final_thresholds.csv", index=False)
print("\n== thresholds: closed set vs open set (true brand removed from dictionary) ==")
print(th.to_string(index=False))


def cover(row, tx):
    low = " ".join(tx).lower()
    ing = [i.strip().lower() for i in prod.loc[row.strip_id, "ingredients"].split("|")
           if i.strip() and "todo" not in i.lower()]
    return sum(fuzz.partial_ratio(i, low) >= 85 for i in ing), len(ing)


ce = ca = tot = 0
for row, tx, n in zip(lab.itertuples(), texts, closed["n_rot"]):
    a, m = cover(row, tx[:n])
    b, _ = cover(row, tx)
    ce += a; ca += b; tot += m
print(f"\ningredient coverage (partial_ratio>=85, loose): early-exit texts {ce}/{tot}, all 4 rotations {ca}/{tot}")

print("\n== OCR text of misses, per rotation (first 150 chars) ==")
for row, tx, (_, c) in zip(lab.itertuples(), texts, closed.iterrows()):
    if not (c["rank"] <= 3 and c["true_score"] >= THR):
        print(f"-- {row.strip_id} {c['brand']} true_score={c['true_score']}")
        for k, t in zip(ROT_ORDER, tx):
            print(f"   rot{k}:", re.sub(r"\s+", " ", t)[:150])

index = build_ingredient_index("data/products.csv")
print("\n== latency sample: real run_back_text_multi, first 5 images, sequential, laptop CPU ==")
for row in list(lab.itertuples())[:5]:
    r = run_back_text_multi(load(row.image_path), cfg, brand_names, index)
    print(row.strip_id, f"{r['seconds']}s", "rotations", r["rotations_used"],
          "top", r["brand_candidates"][:1], "ingredients", r["ingredients"])
print("\nsaved results/text_branch_final_per_pack.csv and text_branch_final_thresholds.csv")
