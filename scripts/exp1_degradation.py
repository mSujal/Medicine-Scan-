"""Exp 1 (SYNTHETIC): degradation curve. Clear back photos -> blur-mask a share of detected word boxes.
legibility = % of detected word boxes left intact (proxy for the proposal's text legibility).
Packs are those read correctly at 100% (selection bias: 100% is high by construction).
Conditions: text only / + front (edited copy of the stored photo = UPPER BOUND; the one real second photo
matched far worse) / + WRONG front (another pack's photo, stress test). DEV, not held-out."""
import os
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageEnhance, ImageOps

from src.preprocess.B0_upscale_sharpen import upscale
from src.preprocess.degrade import degrade, detect_boxes
from src.vision.front import front_images, front_scores
from src.pipeline import load_resources, rank_and_decide
from src.text.text_final import run_text_final

LEVELS, N_SEEDS, MIN_BOXES, THR = (100, 75, 50, 25), 3, 10, 0.75
W = max(2, (os.cpu_count() or 4) - 1)
cfg = yaml.safe_load(open("config.yaml"))
res = load_resources(cfg)
bn = res["brand_names"]
T = cfg.get("front", {}).get("temperature", 0.05)
cfg_ns = copy.deepcopy(cfg)
cfg_ns.setdefault("upscale", {}).setdefault("sharpen", {})["enabled"] = False

lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
backs = lab[(lab["side"] == "back") & lab["strip_id"].isin(set(res["front_ref"][1]))].reset_index(drop=True)
print("strips with a back photo and a stored front:", len(backs))


def load_base(path):
    return upscale(np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("L")), cfg_ns)


def scores_of(img):
    out = run_text_final(img, cfg, bn, res["index"])
    return {bn[n]: s for n, s in out["scores"].items()}


def baseline(i):
    base = load_base(backs.iloc[i].image_path)
    return base, scores_of(base)


with ThreadPoolExecutor(max_workers=W) as ex:
    base_res = list(ex.map(baseline, range(len(backs))))
hits = []
for i, (_, sc) in enumerate(base_res):
    sid = backs.iloc[i].strip_id
    t = sc.get(sid, 0.0)
    if t >= THR and 1 + sum(1 for k, v in sc.items() if k != sid and v >= t) == 1:
        hits.append(i)
print("read correctly at 100%:", [backs.iloc[i].strip_id for i in hits])
with ThreadPoolExecutor(max_workers=W) as ex:
    boxes = list(ex.map(lambda i: detect_boxes(base_res[i][0]), hits))
keep = [(i, b) for i, b in zip(hits, boxes) if len(b) >= MIN_BOXES]
for i, b in zip(hits, boxes):
    print(f"  {backs.iloc[i].strip_id}: {len(b)} word boxes", "" if len(b) >= MIN_BOXES else "(too few, dropped)")
sids = [backs.iloc[i].strip_id for i, _ in keep]
print("packs used:", len(sids))

fimg = front_images("data/labels.csv").drop_duplicates("strip_id").set_index("strip_id")
PERT = [lambda im: im.rotate(10, expand=True),
        lambda im: ImageEnhance.Brightness(im).enhance(0.6),
        lambda im: im.crop((int(im.width * .1), int(im.height * .1), int(im.width * .9), int(im.height * .9)))]
fprobs = {}
for sid in sids:
    im = ImageOps.exif_transpose(Image.open(fimg.loc[sid, "image_path"])).convert("RGB")
    fprobs[sid] = [front_scores(f(im), res["front_ref"], T) for f in PERT]

tasks = [(k, lv, s) for k in range(len(keep)) for lv in LEVELS for s in ((0,) if lv == 100 else range(N_SEEDS))]
print("text runs:", sum(1 for t in tasks if t[1] != 100), "(running, several minutes)")


def run_task(t):
    k, lv, s = t
    i, bx = keep[k]
    if lv == 100:
        return base_res[i][1]
    return scores_of(degrade(base_res[i][0], bx, lv, seed=1000 + s))


with ThreadPoolExecutor(max_workers=W) as ex:
    results = list(ex.map(run_task, tasks))

rows = []
for (k, lv, s), t in zip(tasks, results):
    sid, wrong = sids[k], sids[(k + 1) % len(sids)]
    for cname, f in (("text_only", {}), ("front_edited_copy (UPPER BOUND)", fprobs[sid][s % 3]),
                     ("wrong_front (stress test)", fprobs[wrong][s % 3])):
        ranked, d = rank_and_decide(t, f, res, cfg)
        top = ranked[0][0] if ranked else None
        rows.append(dict(strip_id=sid, legibility=lv, seed=s, condition=cname,
                         status=d["status"], top=top, top_correct=int(top == sid)))
df = pd.DataFrame(rows)
df.to_csv("results/exp1_degradation_rows.csv", index=False)


def summ(g):
    ok, c, p = g.top_correct == 1, g.status == "confident", g.status == "possible"
    return pd.Series({"n": len(g), "top1_argmax": round(ok.mean(), 3),
                      "confident_correct": round((c & ok).mean(), 3), "confident_wrong": round((c & ~ok).mean(), 3),
                      "possible_correct": round((p & ok).mean(), 3), "possible_wrong": round((p & ~ok).mean(), 3),
                      "abstain": round((g.status == "abstain").mean(), 3)})


sm = df.groupby(["condition", "legibility"]).apply(summ).reset_index().sort_values(
    ["condition", "legibility"], ascending=[True, False])
sm.to_csv("results/exp1_degradation.csv", index=False)
print("\n== exp 1 (synthetic; front rows = upper bound / stress test) ==")
print(sm.to_string(index=False))
print("\ntext-only top-1 per pack (mean over seeds):")
print(df[df.condition == "text_only"].pivot_table(index="strip_id", columns="legibility",
                                                  values="top_correct", aggfunc="mean").round(2).to_string())
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c, g in sm.groupby("condition"):
        g = g.sort_values("legibility")
        ax[0].plot(g.legibility, g.top1_argmax, marker="o", label=c)
        ax[1].plot(g.legibility, g.confident_correct, marker="o", label=c)
    ax[0].set_ylabel("top-1 (argmax)"); ax[1].set_ylabel("confident AND correct")
    for a in ax:
        a.set_xlabel("legibility: % of word boxes intact (synthetic, dev)"); a.set_ylim(0, 1.05)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig("results/exp1_degradation.png", dpi=150)
except ImportError:
    print("pip install matplotlib for the PNG")
