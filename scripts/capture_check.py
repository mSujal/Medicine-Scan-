"""Capture-quality metrics for every labelled photo, joined with your notes from products.csv.
Use it to pick thresholds: look at where your 'blurry' / 'glossy' / 'low_quality' packs sit.
Run from the repo root:
    python -m scripts.capture_check
    python -m scripts.capture_check --blur-min 60 --glare-max 0.08 --size-min 1000   # preview flags
Writes results/capture_metrics.csv. Nothing is flagged unless you pass a threshold."""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from src.preprocess.capture_quality import assess_capture


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--products", default="data/products.csv")
    ap.add_argument("--out", default="results/capture_metrics.csv")
    ap.add_argument("--blur-min", type=float, default=None)
    ap.add_argument("--glare-max", type=float, default=None)
    ap.add_argument("--size-min", type=int, default=None)
    a = ap.parse_args(argv)

    lab = pd.read_csv(a.labels, dtype=str).fillna("")
    prod = pd.read_csv(a.products, dtype=str).fillna("")
    notes = dict(zip(prod["strip_id"].str.strip(), prod["notes"]))
    thr = {"blur_var_min": a.blur_min, "glare_share_max": a.glare_max, "min_side_px": a.size_min}
    rows = []
    for _, r in lab.iterrows():
        p = Path(r["image_path"])
        if not p.exists():
            print(f"missing file: {p.name}")
            continue
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        res = assess_capture(img, thr)
        rows.append({"id": r["id"], "side": r["side"], "notes": notes.get(r["strip_id"].strip(), ""),
                     "min_side": res["min_side"], "blur_var": round(res["blur_var"], 1),
                     "glare_share": round(res["glare_share"], 4), "flags": ",".join(res["issues"])})
    df = pd.DataFrame(rows).sort_values("blur_var").reset_index(drop=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))
    print(f"\nwrote {a.out}  ({len(df)} images, sorted by blur_var ascending = blurriest first)")
    if any(v is not None for v in thr.values()):
        print(f"flagged: {int((df['flags'] != '').sum())} of {len(df)}")


if __name__ == "__main__":
    main()