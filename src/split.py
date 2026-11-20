"""Freeze a pack-level split (seed 42). Packs with TODO category get split='no_category'."""
import argparse
import os
import random
from collections import defaultdict

import pandas as pd


def make_split(category_map_csv, out_csv, seed=42, force=False):
    if os.path.exists(out_csv) and not force:
        raise SystemExit(f"{out_csv} exists and is frozen. Use --force to overwrite.")
    df = pd.read_csv(category_map_csv, dtype=str).fillna("")
    by = defaultdict(list)
    for sid, cat in zip(df["strip_id"], df["final"].str.strip()):
        by[cat].append(sid)
    rows = []
    for cat in sorted(by):
        ids = sorted(by[cat])
        if cat == "":
            rows += [(i, "", "no_category") for i in ids]
            continue
        random.Random(f"{seed}-{cat}").shuffle(ids)
        for k, i in enumerate(ids):
            if len(ids) >= 3 and k == 0:
                s = "test"
            elif len(ids) >= 4 and k == 1:
                s = "val"
            else:
                s = "train"
            rows.append((i, cat, s))
    out = pd.DataFrame(rows, columns=["strip_id", "category", "split"]).sort_values("strip_id")
    out.to_csv(out_csv, index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    o = make_split("data/category_map.csv", "data/split.csv", seed=42, force=a.force)
    print(o.groupby(["category", "split"]).size().unstack(fill_value=0))
