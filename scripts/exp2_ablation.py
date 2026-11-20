"""Exp 2: branch ablation text / front / fused. DEV packs, not held-out.
Front queries are PERTURBED COPIES of the reference front image = UPPER BOUND, not accuracy.
Also: leave-one-pack-out open-set check of the front branch (real images)."""
import os
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from src.vision.front import _l2, front_images, front_scores, softmax_scores
from src.vision.embedder import embed_batch
from src.pipeline import load_resources, rank_and_decide
from src.text.text_final import run_text_final

cfg = yaml.safe_load(open("config.yaml"))
res = load_resources(cfg)
X, sids = res["front_ref"]
T = cfg.get("front", {}).get("temperature", 0.05)
print("front references:", len(sids), "packs")

# ---- open-set check of the front branch: drop the pack's own reference, real images
print("\n== front open-set check (own reference removed): max prob given to a WRONG pack ==")
for t in (0.02, 0.05, 0.1):
    mx = []
    for i, s in enumerate(sids):
        keep = [j for j in range(len(sids)) if j != i]
        p = softmax_scores(X[i], (X[keep], [sids[j] for j in keep]), t)
        mx.append(max(p.values()))
    mx = np.array(mx)
    print(f"T={t}: mean {mx.mean():.2f}  false-accept >=0.5: {(mx>=.5).sum()}  >=0.8: {(mx>=.8).sum()}  >=0.9: {(mx>=.9).sum()}  of {len(mx)}")

# ---- text scores per pack (bottles: front+left views merged by max)
lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
back_rows = lab[(lab["side"] != "front") & ~((lab["side"] == "bottle") & False)]
back_rows = back_rows[back_rows["strip_id"].isin(sids)].reset_index(drop=True)


def load(p):
    return np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("L"))


def run(i):
    return run_text_final(load(back_rows.iloc[i].image_path), cfg, res["brand_names"], res["index"])


with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1)) as ex:
    outs = list(ex.map(run, range(len(back_rows))))
t_by = {}
for (_, r), o in zip(back_rows.iterrows(), outs):
    d = t_by.setdefault(r.strip_id, {})
    for n, s in o["scores"].items():
        sid = res["brand_names"][n]
        d[sid] = max(s, d.get(sid, 0.0))
json.dump(t_by, open("results/text_scores_cache.json", "w"))

PERT = {"rot10": lambda im: im.rotate(10, expand=True),
        "dark": lambda im: ImageEnhance.Brightness(im).enhance(0.6),
        "crop80": lambda im: im.crop((int(im.width*.1), int(im.height*.1), int(im.width*.9), int(im.height*.9))),
        "blur": lambda im: im.filter(ImageFilter.GaussianBlur(3))}
fimg = front_images("data/labels.csv").set_index("strip_id")

rows = []
for sid in sids:
    t = t_by.get(sid, {})
    base = ImageOps.exif_transpose(Image.open(fimg.loc[sid, "image_path"])).convert("RGB")
    for mode, use_t, use_f in (("text", 1, 0), ("front", 0, 1), ("fused", 1, 1)):
        variants = ["none"] if not use_f else list(PERT)
        for v in variants:
            f = front_scores(PERT[v](base), res["front_ref"], T) if use_f else {}
            ranked, d = rank_and_decide(t if use_t else {}, f, res, cfg)
            top = ranked[0][0] if ranked else None
            rows.append(dict(strip_id=sid, mode=mode, variant=v, status=d["status"], top=top,
                             top_correct=int(top == sid), score=round(ranked[0][1], 3) if ranked else 0))
df = pd.DataFrame(rows)
df.to_csv("results/exp2_branch_ablation_rows.csv", index=False)
g = df.groupby("mode")
sm = pd.DataFrame({
    "n": g.size(),
    "top1_argmax": g["top_correct"].sum(),
    "confident": g.apply(lambda x: (x.status == "confident").sum()),
    "confident_wrong": g.apply(lambda x: ((x.status == "confident") & (x.top_correct == 0)).sum()),
    "possible": g.apply(lambda x: (x.status == "possible").sum()),
    "possible_wrong": g.apply(lambda x: ((x.status == "possible") & (x.top_correct == 0)).sum()),
    "abstain": g.apply(lambda x: (x.status == "abstain").sum())})
sm.to_csv("results/exp2_branch_ablation.csv")
print("\n== exp 2 (front/fused rows: perturbed reference images = UPPER BOUND; text rows: real back photos) ==")
print(sm.to_string())
print("\nper-pack text-only vs fused (variant none / all four front variants summed):")
pv = df.pivot_table(index="strip_id", columns="mode", values="top_correct", aggfunc="sum")
print(pv.to_string())
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = (sm[["confident", "confident_wrong", "possible", "abstain"]].div(sm["n"], axis=0) * 100).plot.bar(figsize=(7, 4))
    ax.set_ylabel("% of cases (dev; front/fused = upper bound)")
    plt.tight_layout(); plt.savefig("results/exp2_branch_ablation.png", dpi=150)
except ImportError:
    print("pip install matplotlib for the PNG")
