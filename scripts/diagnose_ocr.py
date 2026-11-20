"""Why does OCR miss the brands? Rotation x page-segmentation sweep on raw back/bottle photos.
Run: python -m scripts.diagnose_ocr [--psms 11,6] [--workers 4] [--ids r001,r002] [--limit N]
'auto' = rotation chosen WITHOUT ground truth (most confidently read words).
'oracle' = best rotation using the true brand (upper bound only, not a usable method).
Writes results/diag_ocr.csv, results/diag_ocr_packs.csv
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import pandas as pd
import pytesseract
from PIL import Image, ImageOps
from pytesseract import Output

from src.preprocess.B0_upscale_sharpen import upscale
from src.core.B2_names import load_brand_names, name_candidates, norm_name
from src.config import load_config
from src.text.textbranch import with_upscale

ROOT = Path(__file__).resolve().parents[1]
ROTS = (0, 90, 180, 270)


def load_image(path):
    return ImageOps.exif_transpose(Image.open(ROOT / path)).convert("RGB")


def conf_words(data, min_conf=60, min_letters=3):
    n = 0
    for t, c in zip(data["text"], data["conf"]):
        try:
            c = float(c)
        except (TypeError, ValueError):
            continue
        if c >= min_conf and sum(ch.isalpha() for ch in t) >= min_letters:
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psms", default="11,6")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ids", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    cfg = with_upscale(load_config(), "none", False)          # raw: no upscaling, no sharpening
    lang = "+".join(cfg["ocr"].get("languages", ["eng"]))
    psms = [int(p) for p in a.psms.split(",")]
    prod = pd.read_csv(ROOT / "data/products.csv", dtype=str).fillna("")
    for c in prod.columns:
        prod[c] = prod[c].str.strip()
    lab = pd.read_csv(ROOT / "data/labels.csv", dtype=str).fillna("")
    lab = lab[lab.side.isin(["back", "bottle"])].merge(prod[["strip_id", "brand", "form"]], on="strip_id")
    if a.ids:
        lab = lab[lab.strip_id.isin(a.ids.split(","))]
    if a.limit:
        lab = lab.head(a.limit)
    brand_names = load_brand_names(ROOT / "data/products.csv")

    def job(arg):
        row, rot, psm = arg
        img = load_image(row.image_path)
        gray = upscale(img.rotate(rot, expand=True), cfg)
        data = pytesseract.image_to_data(Image.fromarray(gray), lang=lang, config=f"--psm {psm}",
                                         output_type=Output.DICT)
        text = " ".join(t for t in data["text"] if t.strip())
        cands = name_candidates(text, list(brand_names), top_k=len(brand_names))
        true = norm_name(row.brand)
        rank = next((i for i, c in enumerate(cands, 1) if c["name"] == true), None)
        return {"id": row.id, "strip_id": row.strip_id, "form": row.form, "brand": true, "rot": rot, "psm": psm,
                "conf_words": conf_words(data), "n_chars": len(text), "rank": rank,
                "top1": cands[0]["name"] if cands else ""}

    jobs = [(r, rot, psm) for r in lab.itertuples() for rot in ROTS for psm in psms]
    print(f"{len(lab)} images x {len(ROTS)} rotations x {len(psms)} psm = {len(jobs)} OCR passes ...")
    with ThreadPoolExecutor(a.workers) as ex:
        df = pd.DataFrame(list(ex.map(job, jobs)))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "diag_ocr.csv", index=False)

    def pack_rank(g):
        r = [x for x in g["rank"] if pd.notna(x)]
        return min(r) if r else float("nan")

    rows = []
    for psm in psms:
        d = df[df.psm == psm]
        for form, f in d.groupby("form"):
            ids = f["id"].unique()
            # fixed rotation 0
            r0 = f[f.rot == 0].groupby("strip_id").apply(pack_rank, include_groups=False)
            # auto: per image rotation with most confident words (ties -> smaller rotation)
            auto_rows = [g.sort_values(["conf_words", "rot"], ascending=[False, True]).iloc[0] for _, g in f.groupby("id")]
            auto = pd.DataFrame(auto_rows).groupby("strip_id").apply(pack_rank, include_groups=False)
            # oracle: best rotation by truth per pack
            orc = f.groupby("strip_id").apply(lambda g: pack_rank(g), include_groups=False)
            for name, s in [("rot0", r0), ("auto_rotation", auto), ("oracle_rotation(upper bound)", orc)]:
                rows.append({"psm": psm, "form": form, "mode": name, "n_packs": len(s),
                             "top1": int((s == 1).sum()), "top3": int((s <= 3).sum()), "found_any": int(s.notna().sum())})
    sm = pd.DataFrame(rows)
    print("\n== brand match by rotation strategy (dev packs, closed set of 24; counts of packs)")
    print(sm.to_string(index=False))
    sm.to_csv(out / "diag_ocr_summary.csv", index=False)

    best_psm = sm[(sm["mode"] == "auto_rotation") & (sm.form == "strip")].sort_values("top3", ascending=False).iloc[0].psm
    f = df[(df.psm == best_psm) & (df.form == "strip")]
    print(f"\n== per strip pack at psm {best_psm}: rank at rot0 | auto-chosen rot (rank) | best rot by truth (rank)")
    for sid, g in f.groupby("strip_id"):
        r0 = g[g.rot == 0]["rank"].iloc[0]
        ch = g.sort_values(["conf_words", "rot"], ascending=[False, True]).iloc[0]
        tr = g.sort_values(["rank", "rot"], na_position="last").iloc[0]
        fm = lambda v: "-" if pd.isna(v) else int(v)
        print(f"  {sid} {g.brand.iloc[0]:16} rot0={fm(r0):>2} | auto rot={int(ch.rot):>3} ({fm(ch['rank'])}) "
              f"| oracle rot={int(tr.rot):>3} ({fm(tr['rank'])})")
    print(f"\nwrote {out}/diag_ocr.csv, diag_ocr_summary.csv")


if __name__ == "__main__":
    main()