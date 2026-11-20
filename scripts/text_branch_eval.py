"""Text-branch evaluation on your real back photos + upscaling ablation (experiment 4).
Run: python -m scripts.text_branch_eval            (default: 3 variants, native + 1000px)
     python -m scripts.text_branch_eval --variants all --resolutions native,1400,1000,700
Evaluates every 'back' image (strips) and every 'bottle' image (bottles; pack result = best view).
Writes results/exp4_*.csv, results/exp4_upscaling.png, results/ocr_text/<variant>__<res>/<id>.txt
Lower resolutions are SYNTHETIC: the photo is shrunk before B0 to mimic a low-res capture.
CAVEAT: brand set = the 24 packs in products.csv (closed set) and the ingredient dictionary
contains the evaluation packs' own ingredients, so these numbers are optimistic.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")   # one tesseract thread per call

import pandas as pd
from PIL import Image, ImageOps

from src.core.B3_composition import build_ingredient_index, canonical, near_duplicates
from src.config import load_config
from src.core.B2_names import load_brand_names, norm_name
from src.core.text_eval import brand_rank, prf, set_counts
from src.text.textbranch import run_back_text

ROOT = Path(__file__).resolve().parents[1]
ALL_VARIANTS = [("raw", "none", False), ("bicubic+sharpen", "bicubic", True),
                ("lanczos+sharpen", "lanczos", True), ("sharpen_only", "none", True),
                ("bicubic", "bicubic", False)]
QUICK = {"raw", "bicubic+sharpen", "lanczos+sharpen"}


def load_image(path):
    return ImageOps.exif_transpose(Image.open(ROOT / path)).convert("RGB")


def shrink(img, side):
    if side is None or max(img.size) <= side:
        return img
    s = side / max(img.size)
    return img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="quick", help="quick | all")
    ap.add_argument("--resolutions", default="native,1000")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N images")
    a = ap.parse_args()

    cfg = load_config()
    if "upscale" not in cfg:
        raise SystemExit("config.yaml has no 'upscale:' block. Use the config.yaml from my earlier message.")
    prod = pd.read_csv(ROOT / "data/products.csv", dtype=str).fillna("")
    for c in prod.columns:
        prod[c] = prod[c].str.strip()
    lab = pd.read_csv(ROOT / "data/labels.csv", dtype=str).fillna("")
    lab = lab[lab.side.isin(["back", "bottle"])].merge(prod[["strip_id", "brand", "form", "ingredients"]], on="strip_id")
    if a.limit:
        lab = lab.head(a.limit)

    brand_names = load_brand_names(ROOT / "data/products.csv")
    index = build_ingredient_index(ROOT / "data/products.csv", ROOT / "data/reference_db.csv")
    dups = near_duplicates(index)
    if dups:
        print("WARNING near-duplicate ingredient names (probable typos; fix CSVs, ingredient scores unreliable):")
        for x, y, s in dups:
            print(f"   {x!r} ~ {y!r} ({s})")

    variants = ALL_VARIANTS if a.variants == "all" else [v for v in ALL_VARIANTS if v[0] in QUICK]
    try:
        import cv2
        for m in ("espcn", "edsr"):
            p = cfg["upscale"].get("sr_models", {}).get(m)
            if p and (ROOT / p).exists() and hasattr(cv2, "dnn_superres"):
                cfg["upscale"]["sr_models"][m] = str(ROOT / p)
                variants.append((f"{m}+sharpen", m, True))
    except Exception:
        pass
    ress = [None if r == "native" else int(r) for r in a.resolutions.split(",")]

    sizes = [max(load_image(p).size) for p in lab.image_path]
    n_small = sum(s < cfg["upscale"]["min_long_side"] for s in sizes)
    print(f"{len(lab)} images; long side min/median/max = {min(sizes)}/{sorted(sizes)[len(sizes)//2]}/{max(sizes)}; "
          f"{n_small} are below min_long_side={cfg['upscale']['min_long_side']} (only those get upscaled natively)")
    if n_small == 0:
        print("NOTE: no native image needs upscaling, so native-resolution variants differ only by sharpening "
              "and the size cap. The reduced-resolution runs are the informative ones.")

    gold = {r.strip_id: {canonical(i) for i in r.ingredients.split("|") if i.strip() and i.strip().upper() != "TODO"}
            for r in prod.itertuples()}

    def job(arg):
        row, (vname, method, sharp), res = arg
        rl = "native" if res is None else str(res)
        out = run_back_text(shrink(load_image(row.image_path), res), cfg, brand_names, index, method, sharp)
        d = ROOT / "results" / "ocr_text" / f"{vname}__{rl}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{row.id}.txt").write_text(out["text"], encoding="utf-8")
        pred = {i["ingredient"] for i in out["ingredients"]}
        return {"variant": vname, "res": rl, "id": row.id, "strip_id": row.strip_id, "form": row.form,
                "brand": norm_name(row.brand), "rank": brand_rank(out["brand_candidates"], norm_name(row.brand)),
                "top3": "|".join(c["name"] for c in out["brand_candidates"][:3]),
                "pred_ing": "|".join(sorted(pred)), "gold_ing": "|".join(sorted(gold[row.strip_id])),
                "seconds": out["seconds"], "n_chars": len(out["text"].strip())}

    jobs = [(r, v, res) for res in ress for v in variants for r in lab.itertuples()]
    print(f"running {len(jobs)} OCR passes with {a.workers} workers (seconds are under parallel load) ...")
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, jobs))
    img_df = pd.DataFrame(rows)

    # pack level: best brand rank over views, union of predicted ingredients
    packs = []
    for (v, rl, sid), g in img_df.groupby(["variant", "res", "strip_id"]):
        ranks = [r for r in g["rank"] if pd.notna(r)]
        pred = {i for s in g.pred_ing for i in s.split("|") if i}
        gl = gold[sid]
        tp, fp, fn = set_counts(gl, pred) if gl else (0, 0, 0)
        packs.append({"variant": v, "res": rl, "strip_id": sid, "form": g.form.iloc[0], "brand": g.brand.iloc[0],
                      "rank": min(ranks) if ranks else None, "has_gold_ing": bool(gl), "tp": tp, "fp": fp, "fn": fn})
    pk = pd.DataFrame(packs)
    pk["top1"] = pk["rank"].eq(1)
    pk["top3"] = pk["rank"].le(3).fillna(False)

    summ = []
    for (v, rl, form), g in pk.groupby(["variant", "res", "form"]):
        gi = g[g.has_gold_ing]
        p, r, f = prf(gi.tp.sum(), gi.fp.sum(), gi.fn.sum())
        sec = img_df[(img_df.variant == v) & (img_df.res == rl) & (img_df.form == form)].seconds.mean()
        summ.append({"form": form, "res": rl, "variant": v, "n_packs": len(g), "top1": int(g.top1.sum()),
                     "top3": int(g.top3.sum()), "ing_precision": round(p, 3), "ing_recall": round(r, 3),
                     "ing_f1": round(f, 3), "mean_ocr_sec_parallel": round(sec, 2)})
    sm = pd.DataFrame(summ).sort_values(["form", "res", "variant"])
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    img_df.to_csv(out / "exp4_per_image.csv", index=False)
    pk.to_csv(out / "exp4_pack_level.csv", index=False)
    sm.to_csv(out / "exp4_upscaling_summary.csv", index=False)
    print("\n== SUMMARY (top1/top3 = packs with correct brand ranked 1st / in top 3, closed set of 24)")
    print(sm.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = sm[sm.form == "strip"]
    resl = list(dict.fromkeys(st.res))
    fig, axes = plt.subplots(1, len(resl), figsize=(5 * len(resl), 4), squeeze=False, sharey=True)
    for ax, rl in zip(axes[0], resl):
        g = st[st.res == rl]
        n = g.n_packs.iloc[0]
        x = range(len(g))
        ax.bar([i - 0.27 for i in x], g.top1 / n, 0.27, label="brand top-1")
        ax.bar(list(x), g.top3 / n, 0.27, label="brand top-3")
        ax.bar([i + 0.27 for i in x], g.ing_f1, 0.27, label="ingredient F1")
        ax.set_xticks(list(x)); ax.set_xticklabels(g.variant, rotation=30, ha="right")
        ax.set_title(f"strips, long side: {rl} (n={n})"); ax.set_ylim(0, 1)
    axes[0][0].legend(); axes[0][0].set_ylabel("score")
    fig.suptitle("Exp 4: upscaling ablation (real photos; lower resolutions are synthetic)")
    fig.tight_layout(); fig.savefig(out / "exp4_upscaling.png", dpi=150)

    best = sm.sort_values(["top3", "ing_f1"], ascending=False).iloc[0]
    print(f"\n== brand failures (rank None or >3) for best row: {best.variant} @ {best.res} ({best.form})")
    bad = pk[(pk.variant == best.variant) & (pk.res == best.res) & (pk.form == best.form) & ~pk.top3]
    for r in bad.itertuples():
        t3 = img_df[(img_df.variant == best.variant) & (img_df.res == best.res) & (img_df.strip_id == r.strip_id)].top3.tolist()
        print(f"   {r.strip_id} true={r.brand!r} rank={None if pd.isna(r.rank) else int(r.rank)} candidates={t3}")
    print(f"\nwrote {out}/exp4_upscaling_summary.csv, exp4_pack_level.csv, exp4_per_image.csv, exp4_upscaling.png")


if __name__ == "__main__":
    main()