"""End-to-end evaluation against a labels CSV.

Reads a labels CSV (either data/visual_train_labels.csv or
data/real_test_labels.csv), runs predict_from_paths on each row, and reports
the four plan numbers:

  * brand accuracy          (vision-assisted)
  * usage accuracy          (text-branch; honest for source=real)
  * abstain rate            (how often the pipeline refuses to answer)
  * confidently-wrong rate  (answered but wrong; the number that matters)

Special value: truth_usage == "not_medicine" means the row is a non-medicine
object. Correct behaviour is abstention; ANY answer on such a row counts as
confidently wrong. Non-medicine rows do not count in usage_accuracy (there is
no category to match); they count in abstain_rate and confidently_wrong_rate.

Usage (from repo root):

    # sanity: eval on the training set (brand accuracy is biased, usage is honest)
    python -m scripts.eval_e2e --labels data/visual_train_labels.csv

    # real photos only
    python -m scripts.eval_e2e --labels data/real_test_labels.csv --source real

    # held-out split (pack_ids not in the training labels)
    python -m scripts.eval_e2e --labels data/real_test_labels.csv --split test

    # dump per-row predictions for review
    python -m scripts.eval_e2e --labels data/real_test_labels.csv --dump results/eval_predictions.csv
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from src.category_map import CANONICAL, canonical_category
from src.config import PROJECT_ROOT, load_config


def _canon_or_not_medicine(v) -> str:
    """Preserve 'not_medicine' verbatim; canonicalise everything else."""
    if isinstance(v, str) and v.strip().lower() == "not_medicine":
        return "not_medicine"
    return canonical_category(v)


def _load_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "path" not in df.columns:
        raise ValueError(f"{path} has no 'path' column")
    if "truth_usage" not in df.columns:
        raise ValueError(f"{path} has no 'truth_usage' column")
    # Canonicalise truth_usage (keep not_medicine unchanged)
    df["truth_usage"] = df["truth_usage"].apply(_canon_or_not_medicine)
    # Keep only rows whose image file exists
    missing = [p for p in df["path"] if not Path(p).exists()]
    if missing:
        print(f"[eval] WARNING: {len(missing)} paths do not exist, skipping them")
        for p in missing[:5]:
            print(f"  missing: {p}")
        df = df[df["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    return df


def _predict_one(row: pd.Series) -> dict:
    """Run the pipeline on one labels row. Imports are lazy so eval is cheap."""
    from src.pipeline import predict_from_paths
    try:
        path_b = row["path_b"] if "path_b" in row and pd.notna(row["path_b"]) else None
        return predict_from_paths(row["path"], path_b)
    except FileNotFoundError as e:
        return {"status": "error", "abstain_reason": f"FileNotFoundError: {e}"}
    except Exception as e:
        return {"status": "error", "abstain_reason": f"{type(e).__name__}: {e}"}


def _split_test(df: pd.DataFrame, train_labels_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by pack_id: rows whose pack_id appears in train_labels are 'train';
    the rest are 'test'."""
    if "pack_id" not in df.columns or not train_labels_path.is_file():
        return df, pd.DataFrame(columns=df.columns)
    train_df = pd.read_csv(train_labels_path)
    if "pack_id" not in train_df.columns:
        return df, pd.DataFrame(columns=df.columns)
    train_packs = set(train_df["pack_id"].dropna().astype(str))
    is_test = df["pack_id"].astype(str).apply(lambda p: p not in train_packs)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def _score(predictions: list[dict], labels: pd.DataFrame) -> dict:
    """Compute the four plan numbers plus per-category breakdown.

    not_medicine rows: any 'success' counts as confidently_wrong; abstention is
    the correct behaviour. They do not contribute to usage_accuracy (no
    category to match), but they do contribute to abstain_rate and
    confidently_wrong_rate.
    """
    n = len(labels)
    if n == 0:
        return {"n": 0}

    brand_ok = brand_total = 0
    usage_ok = usage_total = 0
    abstained = 0
    confident_wrong = 0
    per_usage_ok: Counter = Counter()
    per_usage_total: Counter = Counter()
    confusion: dict[str, Counter] = {}

    rows = []
    for i, (_, label) in enumerate(labels.iterrows()):
        pred = predictions[i]
        pred_status = pred.get("status", "error")
        pred_usage = (pred.get("use_case") or "").lower()
        pred_brand = (pred.get("brand") or "").lower()
        truth_usage = label["truth_usage"]           # already canonical or not_medicine
        truth_brand = str(label.get("truth_brand", "")).strip().lower()
        abstain = pred_status != "success"

        if abstain:
            abstained += 1
        else:
            if truth_usage == "not_medicine":
                # Any answer on a non-medicine is confidently wrong.
                confident_wrong += 1
            else:
                usage_total += 1
                per_usage_total[truth_usage] += 1
                if pred_usage == truth_usage:
                    usage_ok += 1
                    per_usage_ok[truth_usage] += 1
                else:
                    confident_wrong += 1
            if truth_brand and pred_brand and truth_brand != "none":
                brand_total += 1
                if pred_brand == truth_brand:
                    brand_ok += 1

        confusion.setdefault(truth_usage, Counter())[pred_usage or "<abstain>"] += 1
        rows.append({
            "path": label["path"],
            "truth_usage": truth_usage,
            "truth_brand": truth_brand,
            "pred_status": pred_status,
            "pred_usage": pred_usage,
            "pred_brand": pred_brand,
            "confidence": pred.get("confidence", 0.0),
            "abstain_reason": pred.get("abstain_reason"),
        })

    return {
        "n": n,
        "brand_ok": brand_ok,
        "brand_total": brand_total,
        "brand_accuracy": brand_ok / brand_total if brand_total else None,
        "usage_ok": usage_ok,
        "usage_total": usage_total,
        "usage_accuracy": usage_ok / usage_total if usage_total else None,
        "abstained": abstained,
        "abstain_rate": abstained / n,
        "confident_wrong": confident_wrong,
        "confidently_wrong_rate": confident_wrong / n,
        "coverage": (n - abstained) / n,
        "per_usage": {
            u: {
                "accuracy": per_usage_ok[u] / per_usage_total[u],
                "n": per_usage_total[u],
            }
            for u in per_usage_total
        },
        "confusion": {u: dict(c) for u, c in confusion.items()},
        "rows": rows,
    }


def _print_report(result: dict, title: str = ""):
    if result.get("n", 0) == 0:
        print(f"\n{title}: no rows to evaluate")
        return
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    n = result["n"]
    print(f"Rows evaluated:           {n}")
    print(f"Brand accuracy (vision):  "
          f"{result['brand_ok']}/{result['brand_total']} = "
          f"{(result['brand_accuracy'] or 0):.1%}")
    print(f"Usage accuracy (text):    "
          f"{result['usage_ok']}/{result['usage_total']} = "
          f"{(result['usage_accuracy'] or 0):.1%}")
    print(f"Abstained:                {result['abstained']}/{n} = "
          f"{result['abstain_rate']:.1%}")
    print(f"Confidently wrong:        {result['confident_wrong']}/{n} = "
          f"{result['confidently_wrong_rate']:.1%}")
    print(f"Coverage (answered):      {result['coverage']:.1%}")
    if result["per_usage"]:
        print(f"\nPer usage category:")
        for u, s in sorted(result["per_usage"].items()):
            print(f"  {u:20s} {s['accuracy']:.1%} ({s['n']} rows)")
    if result["confusion"]:
        print(f"\nConfusion (rows=truth, cols=pred):")
        for truth, preds in sorted(result["confusion"].items()):
            print(f"  {truth:20s} -> {dict(preds)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True,
                    help="labels CSV (visual_train_labels.csv or real_test_labels.csv)")
    ap.add_argument("--source", default=None,
                    help="filter rows by source column (real|collected|online)")
    ap.add_argument("--split", choices=["all", "train", "test"], default="all",
                    help="all rows / only train pack_ids / only held-out pack_ids")
    ap.add_argument("--train-labels", default="data/visual_train_labels.csv",
                    help="labels to define the train split (used when --split != all)")
    ap.add_argument("--dump", default=None,
                    help="write per-row predictions to this CSV")
    args = ap.parse_args()

    cfg = load_config()
    labels_path = Path(args.labels)
    if not labels_path.is_absolute():
        labels_path = PROJECT_ROOT / labels_path
    if not labels_path.is_file():
        raise SystemExit(f"labels file not found: {labels_path}")

    df = _load_labels(labels_path)

    if args.source and "source" in df.columns:
        df = df[df["source"] == args.source].reset_index(drop=True)

    if args.split != "all":
        train_path = Path(args.train_labels)
        if not train_path.is_absolute():
            train_path = PROJECT_ROOT / train_path
        train_df, test_df = _split_test(df, train_path)
        df = train_df if args.split == "train" else test_df

    print(f"[eval] {len(df)} rows to evaluate from {labels_path}")
    if len(df) == 0:
        raise SystemExit("nothing to evaluate after filtering")

    predictions = []
    for _, row in df.iterrows():
        print(f"  predicting {Path(row['path']).name}...")
        predictions.append(_predict_one(row))

    result = _score(predictions, df)
    _print_report(result, title=f"Eval on {labels_path.name}"
                                 + (f" (source={args.source})" if args.source else "")
                                 + (f" (split={args.split})" if args.split != "all" else ""))

    if args.dump:
        dump_path = Path(args.dump)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(result["rows"]).to_csv(dump_path, index=False)
        print(f"\n[eval] per-row predictions -> {dump_path}")
        json_path = Path(args.dump).with_suffix(".json")
        summary = {k: v for k, v in result.items() if k != "rows"}
        json_path.write_text(json.dumps(summary, indent=2, default=str))
        print(f"[eval] summary -> {json_path}")


if __name__ == "__main__":
    main()