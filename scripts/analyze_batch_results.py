"""Aggregate a batch_backs run: per-reason, per-category, per-backend counts.

Reads results/batch_backs/summary.csv (produced by scripts/batch_ocr_backs.py).

Usage:

    python -m scripts.analyze_batch_results
    python -m scripts.analyze_batch_results --dir results/batch_backs
    python -m scripts.analyze_batch_results --dir results/batch_backs --only-failed
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT


def _pct(n: int, d: int) -> str:
    return f"{n}/{d} ({n / d:.1%})" if d else "0/0"


def _print_counter(title: str, counter: Counter, total: int):
    print(f"\n{title}")
    if not counter:
        print("  (none)")
        return
    for k, v in sorted(counter.items(), key=lambda kv: -kv[1]):
        label = k if k is not None else "<empty>"
        print(f"  {str(label):40s} {_pct(v, total)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/batch_backs")
    ap.add_argument("--only-failed", action="store_true",
                    help="only show rows where abstain_reason is not None")
    args = ap.parse_args()

    root = Path(args.dir)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    csv = root / "summary.csv"
    if not csv.is_file():
        raise SystemExit(f"summary.csv not found at {csv}")

    df = pd.read_csv(csv)
    if args.only_failed:
        df = df[df["abstain_reason"].notna()]
    n = len(df)
    print(f"Rows: {n} (from {csv})")

    _print_counter("Status", Counter(df["status"].fillna("<none>")), n)
    _print_counter("Abstain reasons", Counter(df["abstain_reason"].fillna("<success>")), n)
    _print_counter("Use cases", Counter(df["use_case"].fillna("<none>")), n)
    _print_counter("Text backends", Counter(df["text_backend"].fillna("<none>")), n)
    _print_counter("Ingredients found", Counter(df["ingredients_found"].fillna(False)), n)
    _print_counter("Vision accepted", Counter(df["vision_accepted"].fillna(False)), n)
    _print_counter("Vision reject reasons",
                   Counter(df["vision_reject_reason"].fillna("<accepted or none>")), n)

    # rows with text but no use_case (shouldn't happen, but if it does, it's a bug)
    stuck = df[(df["ingredients_found"] == True) & (df["status"] != "success")]
    if len(stuck):
        print(f"\n⚠️  {len(stuck)} rows with ingredients found but status != success")
        for _, r in stuck.iterrows():
            print(f"  {r['path']} -> {r['abstain_reason']}")

    # rows that abstained with no_ingredients — these need back photos or OCR help
    no_ing = df[df["abstain_reason"].fillna("").str.contains("no ingredients", case=False)]
    if len(no_ing):
        print(f"\n⚠️  {len(no_ing)} rows abstained with no_ingredients_from_text — OCR may have failed:")
        for _, r in no_ing.head(20).iterrows():
            print(f"  {r['path']}  (backend={r['text_backend']})")
        if len(no_ing) > 20:
            print(f"  ... and {len(no_ing) - 20} more")

    # rows that succeeded — sanity check that use_case isn't "Unknown"
    succ = df[df["status"] == "success"]
    if len(succ):
        unknown = succ[succ["use_case"].fillna("").str.lower() == "unknown"]
        if len(unknown):
            print(f"\n⚠️  {len(unknown)} successful rows with use_case='Unknown' — "
                  f"category resolution likely missing:")
            for _, r in unknown.head(10).iterrows():
                print(f"  {r['path']} ingredients={r['ingredients']}")

    # average elapsed time
    if "elapsed_sec" in df.columns:
        print(f"\nAvg time per image: {df['elapsed_sec'].mean():.2f}s  "
              f"(max {df['elapsed_sec'].max():.2f}s)")


if __name__ == "__main__":
    main()