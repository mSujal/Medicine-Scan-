"""Text-branch OCR sweep, Tesseract only. DEV packs, closed set, dictionary includes eval packs: optimistic."""
import os
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image, ImageOps
from rapidfuzz import fuzz

from src.core.B2_names import load_brand_names, name_candidates

THR = 0.75
MAXSIDE = 2400
brand_names = load_brand_names("data/products.csv")      # {normalised brand: strip_id}
sid2brand = {v: k for k, v in brand_names.items()}
names = list(brand_names)
prod = pd.read_csv("data/products.csv", dtype=str).fillna("").set_index("strip_id")
lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
lab = lab[lab["side"].isin(["back", "left"]) & lab["strip_id"].isin(sid2brand)]
packs = sorted(lab["strip_id"].unique())
print("images:", len(lab), "packs:", len(packs), "sides:", lab["side"].value_counts().to_dict())


def load_gray(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("L")
    g = np.asarray(im)
    s = max(g.shape) / MAXSIDE
    if s > 1:
        g = cv2.resize(g, (round(g.shape[1] / s), round(g.shape[0] / s)), interpolation=cv2.INTER_AREA)
    return g


PREPS = {
    "gray": lambda g: g,
    "clahe": lambda g: cv2.createCLAHE(2.5, (8, 8)).apply(g),
    "inv": lambda g: 255 - g,
    "adapt": lambda g: cv2.adaptiveThreshold(cv2.GaussianBlur(g, (3, 3), 0), 255,
                                             cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15),
}
PSMS = (11, 12)
grays = {p: load_gray(p) for p in lab["image_path"]}


def job(t):
    sid, path, k, prep = t
    arr = np.ascontiguousarray(np.rot90(PREPS[prep](grays[path]), k))
    return [(sid, k * 90, prep, psm,
             pytesseract.image_to_string(arr, lang="eng", config=f"--psm {psm}")) for psm in PSMS]


def brand_scores(text):
    out = {}
    for c in name_candidates(text, names, top_k=len(names), min_score=0.0):
        s = c.get("score", c.get("similarity"))
        if s is None:
            sys.exit(f"unknown score key in candidate, keys: {list(c)}")
        out[c["name"]] = float(s)
    return out


tasks = [(r.strip_id, r.image_path, k, prep) for r in lab.itertuples() for k in range(4) for prep in PREPS]
print("OCR calls:", len(tasks) * len(PSMS), "(running, several minutes)")
t0 = time.time()
with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1)) as ex:
    results = [x for r in ex.map(job, tasks) for x in r]
print(f"sweep time {time.time() - t0:.0f}s")

scores, best_text, ing_best, rows = {}, {}, {}, []
for sid, rot, prep, psm, text in results:
    key = (sid, rot, prep, psm)
    bs = brand_scores(text)
    m = scores.setdefault(key, {})
    for b, s in bs.items():
        m[b] = max(s, m.get(b, 0.0))
    ts = bs.get(sid2brand[sid], 0.0)
    if ts >= best_text.get(sid, (-1,))[0]:
        best_text[sid] = (ts, f"rot{rot}_{prep}_p{psm}", text)
    low = text.lower()
    for ing in [i.strip().lower() for i in prod.loc[sid, "ingredients"].split("|")]:
        if ing and "todo" not in ing:
            d = ing_best.setdefault(sid, {})
            d[ing] = max(d.get(ing, 0), fuzz.partial_ratio(ing, low))
for key, m in scores.items():
    rows.append({"strip_id": key[0], "rot": key[1], "prep": key[2], "psm": key[3],
                 "true_score": round(m.get(sid2brand[key[0]], 0.0), 3)})
os.makedirs("results/ocr_variants", exist_ok=True)
pd.DataFrame(rows).to_csv("results/ocr_sweep_per_pack.csv", index=False)


def merged(keyfilter):
    out = {}
    for sid in packs:
        m = {}
        for key, sc in scores.items():
            if key[0] == sid and keyfilter(key):
                for b, s in sc.items():
                    m[b] = max(s, m.get(b, 0.0))
        out[sid] = m
    return out


def evaluate(per_pack):
    t1 = t3 = wrong = 0
    for sid, m in per_pack.items():
        true = sid2brand[sid]
        t = m.get(true, 0.0)
        rank = 1 + sum(1 for s in m.values() if s > t)
        top = max(m.items(), key=lambda x: x[1]) if m else (None, 0.0)
        t1 += rank == 1 and t >= THR
        t3 += rank <= 3 and t >= THR
        wrong += top[1] >= THR and top[0] != true
    return t1, t3, wrong


table = []
for rot in (0, 90, 180, 270):
    for prep in PREPS:
        for psm in PSMS:
            table.append((f"single rot{rot}_{prep}_p{psm}",) + evaluate(merged(lambda k: k[1:] == (rot, prep, psm))))
for prep in PREPS:
    for psm in PSMS:
        table.append((f"4rot {prep}_p{psm}",) + evaluate(merged(lambda k: k[2:] == (prep, psm))))
table.append(("ALL variants",) + evaluate(merged(lambda k: True)))
tdf = pd.DataFrame(table, columns=["variant", "top1", "top3", "wrong_confident"])
tdf["n_packs"] = len(packs)
tdf.to_csv("results/ocr_sweep_summary.csv", index=False)
print("\n== groups (4rot, ALL) ==")
print(tdf[~tdf["variant"].str.startswith("single")].sort_values("top3", ascending=False).to_string(index=False))
print("\n== best 8 single variants ==")
print(tdf[tdf["variant"].str.startswith("single")].sort_values(["top3", "top1"], ascending=False).head(8).to_string(index=False))
print("\n== rot0 gray p11 (current baseline) ==")
print(tdf[tdf["variant"] == "single rot0_gray_p11"].to_string(index=False))

allm = merged(lambda k: True)
print("\n== per pack under ALL (true score, rank, ingredient coverage >=85) ==")
miss = []
for sid in packs:
    true = sid2brand[sid]
    t = allm[sid].get(true, 0.0)
    rank = 1 + sum(1 for s in allm[sid].values() if s > t)
    ing = ing_best.get(sid, {})
    cov = f"{sum(v >= 85 for v in ing.values())}/{len(ing)}" if ing else "n/a"
    print(f"{sid:5s} {true:18s} score={t:.2f} rank={rank:2d} ing={cov}  best={best_text[sid][1]}")
    if not (rank <= 3 and t >= THR):
        miss.append(sid)
for sid in packs:
    with open(f"results/ocr_variants/{sid}_{sid2brand[sid]}.txt", "w") as f:
        f.write(best_text[sid][2])
print("\n== OCR text (best variant) of packs still missed ==")
for sid in miss:
    print(f"-- {sid} {sid2brand[sid]} [{best_text[sid][1]}]:", re.sub(r"\s+", " ", best_text[sid][2])[:350])
print("\nsaved results/ocr_sweep_summary.csv, ocr_sweep_per_pack.csv, ocr_variants/*.txt")
