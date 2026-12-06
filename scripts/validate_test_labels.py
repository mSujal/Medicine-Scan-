"""Validate a labels CSV before you use it in eval_e2e.

Checks:
  * every `path` exists on disk
  * every `truth_usage` is in CANONICAL or is the special value "not_medicine"
  * every row has a `pack_id` (warns if missing but continues)
  * pack_id consistency: same pack_id shouldn't have conflicting truth_usage
  * reports counts per source / condition / category

Usage:

    python -m scripts.validate_test_labels data/real_test_labels.csv
    python -m scripts.validate_test_labels data/real_test_labels.csv --strict
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from src.category_map import CANONICAL, canonical_category
from src.config import PROJECT_ROOT

# not_medicine is a test-set-only label. It is NOT a real category the pipeline
# should ever output. It lives here, not in category_map.CANONICAL, on purpose.
VALID_TRUTH_USAGE = CANONICAL | {"not_medicine"}


def _canon_or_not_medicine(v) -> str:
    """Preserve 'not_medicine' verbatim; canonicalise everything else."""
    if isinstance(v, str) and v.strip().lower() == "not_medicine":
        return "not_medicine"
    return canonical_category(v)


def _check(df: pd.DataFrame, path: Path, strict: bool) -> bool:
    ok = True

    if "path" not in df.columns:
        print(f"ERROR: {path} has no 'path' column")
        return False
    if "truth_usage" not in df.columns:
        print(f"ERROR: {path} has no 'truth_usage' column")
        return False

    # paths exist
    missing = [p for p in df["path"] if not Path(p).exists()]
    if missing:
        print(f"ERROR: {len(missing)} path(s) do not exist:")
        for p in missing[:10]:
            print(f"  {p}")
        if len(missing) > 10:
            print(f"  ... and {len(missing) - 10} more")
        ok = False

    # truth_usage canonical (or not_medicine)
    bad_usage = []
    for v in df["truth_usage"].dropna().unique():
        if isinstance(v, str) and v.strip().lower() == "not_medicine":
            continue
        c = canonical_category(v)
        if c == "unknown":
            bad_usage.append(v)
    if bad_usage:
        print(f"ERROR: truth_usage values not in CANONICAL and not 'not_medicine':")
        for v in bad_usage:
            print(f"  {v!r}  (add to _ALIASES in src/category_map.py if it's a real category)")
        ok = False

    # pack_id present
    if "pack_id" not in df.columns:
        print("WARNING: no 'pack_id' column; you cannot split by pack later")
        if strict:
            ok = False
    elif df["pack_id"].isna().any():
        n = int(df["pack_id"].isna().sum())
        print(f"WARNING: {n} row(s) have no pack_id")

    # pack_id consistency: same pack shouldn't have two truth_usages
    if "pack_id" in df.columns:
        conflicts = []
        for pack, g in df.groupby("pack_id"):
            if pd.isna(pack):
                continue
            usages = set(g["truth_usage"].dropna().apply(_canon_or_not_medicine))
            if len(usages) > 1:
                conflicts.append((pack, sorted(usages)))
        if conflicts:
            print(f"ERROR: pack_id with multiple truth_usage values (inconsistent labels):")
            for pack, usages in conflicts:
                print(f"  {pack}: {usages}")
            ok = False

    # reports (informational)
    print("\n--- counts ---")
    print(f"rows:       {len(df)}")
    if "source" in df.columns:
        print(f"by source:  {dict(Counter(df['source'].dropna()))}")
    if "condition" in df.columns:
        print(f"by cond:    {dict(Counter(df['condition'].dropna()))}")
    if "product_form" in df.columns:
        print(f"by form:    {dict(Counter(df['product_form'].dropna()))}")
    print(f"by usage:   {dict(Counter(df['truth_usage'].dropna().apply(_canon_or_not_medicine)))}")
    if "pack_id" in df.columns:
        n_packs = df["pack_id"].dropna().nunique()
        print(f"unique packs: {n_packs}")
        if n_packs < 5:
            print(f"WARNING: only {n_packs} unique packs; consider 5+ for directional reading")

    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="labels CSV to validate")
    ap.add_argument("--strict", action="store_true",
                    help="treat warnings as errors")
    args = ap.parse_args()

    path = Path(args.csv)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise SystemExit(f"file not found: {path}")

    df = pd.read_csv(path)
    print(f"Validating {path} ({len(df)} rows)")
    ok = _check(df, path, args.strict)
    if ok:
        print("\nOK")
        raise SystemExit(0)
    print("\nFAILED")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
