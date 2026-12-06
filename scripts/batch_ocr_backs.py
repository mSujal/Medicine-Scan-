"""Batch-run the pipeline on every back-image in data/raw/{collected,online,real}/.

Writes:
  results/batch_backs/<relpath>.json    per-image full result (predict + OCR detail)
  results/batch_backs/summary.json      list of one-line summary per image
  results/batch_backs/summary.csv       same, as CSV for quick inspection

Loads the model once. Useful for debugging "why does abstain happen?" at scale.

Usage:

    python -m scripts.batch_ocr_backs
    python -m scripts.batch_ocr_backs --dirs collected,online,real
    python -m scripts.batch_ocr_backs --pattern "*back*" --out results/batch_backs
    python -m scripts.batch_ocr_backs --only data/raw/real/allegra_back_1.jpg
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from PIL import Image

from src.config import PROJECT_ROOT
from src.pipeline import get_resources, predict


def _find_backs(dirs: list[str], pattern: str) -> list[Path]:
    out = []
    for d in dirs:
        root = PROJECT_ROOT / "data" / "raw" / d
        if not root.is_dir():
            print(f"WARNING: {root} is not a directory, skipping")
            continue
        out.extend(p for p in root.glob(pattern) if p.is_file())
    return sorted(out)


def _predict_one(path: Path, cfg, ref_db, brand_db, vis_emb, vis_ids, comp_db) -> dict:
    img = Image.open(path).convert("RGB")
    t0 = time.time()
    try:
        result = predict(
            img_A=None,          # treat the back as the "back" image
            img_B=img,
            cfg=cfg,
            ref_db=ref_db,
            brand_db=brand_db,
            vis_embeddings=vis_emb,
            vis_strip_ids=vis_ids,
            comp_db=comp_db,
        )
    except Exception as e:
        return {"path": str(path), "error": f"{type(e).__name__}: {e}"}
    elapsed = time.time() - t0
    result["_meta"] = {"path": str(path), "elapsed_sec": round(elapsed, 2)}
    return result


def _summary_row(path: Path, result: dict) -> dict:
    if "error" in result:
        return {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "error": result["error"],
        }
    text = result.get("text") or {}
    vis = result.get("vision") or {}
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "status": result.get("status"),
        "abstain_reason": result.get("abstain_reason"),
        "use_case": result.get("use_case"),
        "confidence": result.get("confidence"),
        "brand": result.get("brand"),
        "brand_source": result.get("brand_source"),
        "ingredients_found": text.get("ingredients_found"),
        "ingredients": ";".join(text.get("ingredients") or []),
        "text_backend": text.get("backend"),
        "vision_brand": vis.get("predicted_brand"),
        "vision_accepted": vis.get("accepted"),
        "vision_similarity": vis.get("similarity"),
        "vision_margin": vis.get("margin"),
        "vision_reject_reason": vis.get("reject_reason"),
        "warnings_count": len(result.get("warnings") or []),
        "elapsed_sec": result["_meta"]["elapsed_sec"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="collected,online,real",
                    help="comma-separated subdirs of data/raw/")
    ap.add_argument("--pattern", default="*back*",
                    help="glob pattern; default '*back*' (any file with 'back' in the name)")
    ap.add_argument("--out", default="results/batch_backs",
                    help="output directory")
    ap.add_argument("--only", nargs="*", default=None,
                    help="explicit file paths (bypasses --dirs/--pattern if given)")
    args = ap.parse_args()

    if args.only:
        paths = [Path(p) if Path(p).is_absolute() else PROJECT_ROOT / p
                 for p in args.only]
        paths = [p for p in paths if p.is_file()]
    else:
        dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
        paths = _find_backs(dirs, args.pattern)

    if not paths:
        raise SystemExit("no files matched")

    print(f"[batch] {len(paths)} files to process")
    for p in paths:
        print(f"  {p.relative_to(PROJECT_ROOT)}")

    out_dir = PROJECT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[batch] loading resources...")
    t0 = time.time()
    cfg, ref_db, brand_db, vis_emb, vis_ids, comp_db = get_resources()
    print(f"[batch] resources ready in {time.time() - t0:.1f}s")

    rows = []
    errors = []
    for i, path in enumerate(paths, 1):
        rel = path.relative_to(PROJECT_ROOT)
        print(f"[batch] {i}/{len(paths)}: {rel}")
        try:
            result = _predict_one(path, cfg, ref_db, brand_db, vis_emb, vis_ids, comp_db)
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            errors.append({"path": str(rel), "error": f"{type(e).__name__}: {e}"})
            continue

        # per-image JSON
        out_path = out_dir / (str(rel).replace("/", "__") + ".json")
        out_path.write_text(json.dumps(result, indent=2, default=str))

        row = _summary_row(path, result)
        rows.append(row)
        print(f"  status={row.get('status')} "
              f"abstain={row.get('abstain_reason')} "
              f"use_case={row.get('use_case')} "
              f"ingredients={row.get('ingredients') or '—'}")

    # summary
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2, default=str))
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2))

    print(f"\n[batch] done")
    print(f"  processed: {len(rows)}")
    print(f"  errors:    {len(errors)}")
    print(f"  output:    {out_dir}")
    print(f"  summary:   {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()