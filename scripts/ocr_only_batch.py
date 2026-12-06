"""OCR-only batch: run EasyOCR on every image, save raw text + confidence.

No matcher, no vision, no decision. Just OCR. Useful for "what does OCR
actually see on this image?" debugging.

Outputs:
  results/ocr_only/<relpath>.json    per-image: {path, ocr_text, ocr_conf, ...}
  results/ocr_only/summary.csv       one row per image: path, chars, conf, first_line
  results/ocr_only/summary.json      same as CSV but as JSON list

Usage:

    python -m scripts.ocr_only_batch
    python -m scripts.ocr_only_batch --pattern "*back*"
    python -m scripts.ocr_only_batch --dirs collected
    python -m scripts.ocr_only_batch --only data/raw/collected/allegra_back_1.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from PIL import Image

from src.config import PROJECT_ROOT, load_config
from src.preprocess import get_ocr_variants, prepare_foil
from src.text_branch.ocr import _collect, _read, get_easyocr_reader


def _find_images(dirs: list[str], pattern: str) -> list[Path]:
    out = []
    for d in dirs:
        root = PROJECT_ROOT / "data" / "raw" / d
        if not root.is_dir():
            continue
        out.extend(p for p in root.glob(pattern) if p.is_file())
    return sorted(out)


def _ocr_one(path: Path, reader, cfg: dict) -> dict:
    """Run the same OCR pipeline as text_branch/ocr.py, but return everything."""
    t0 = time.time()
    try:
        img = Image.open(path).convert("RGB")
    except Exception as e:
        return {"path": str(path), "error": f"load failed: {type(e).__name__}: {e}"}

    try:
        rgb, info = prepare_foil(img)
    except Exception as e:
        return {"path": str(path), "error": f"preprocess failed: {type(e).__name__}: {e}"}

    try:
        ocfg = cfg.get("ocr", {})
        variants = get_ocr_variants(rgb)
        runs = _collect(reader, variants, ocfg, cfg, ref_db=None)
        # _collect returns a list of runs; each run is {variant, rot, text, conf, ...}
        # No matcher (ref_db=None), so ingredients/category are empty — that's fine,
        # we only care about `text` and `conf`.
    except Exception as e:
        return {"path": str(path), "error": f"ocr failed: {type(e).__name__}: {e}"}

    # Pick the run with the most text at the highest confidence
    if not runs:
        return {
            "path": str(path), "ocr_text": "", "ocr_conf": 0.0,
            "crop_found": info.get("crop_found"),
            "glare": info.get("glare"), "sharpness": info.get("sharpness"),
            "n_runs": 0, "elapsed_sec": round(time.time() - t0, 2),
        }

    best = max(runs, key=lambda r: (len(r.get("text") or ""), r.get("conf", 0.0)))
    return {
        "path": str(path),
        "ocr_text": best.get("text", ""),
        "ocr_conf": round(best.get("conf", 0.0), 4),
        "best_variant": best.get("variant"),
        "best_rot": best.get("rot"),
        "crop_found": info.get("crop_found"),
        "glare": info.get("glare"),
        "sharpness": info.get("sharpness"),
        "n_runs": len(runs),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _summary_row(path: Path, result: dict) -> dict:
    if "error" in result:
        return {"path": str(path.relative_to(PROJECT_ROOT)), "error": result["error"]}
    text = result.get("ocr_text") or ""
    first_line = text.split("\n")[0][:80] if text else ""
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "chars": len(text),
        "words": len(text.split()) if text else 0,
        "ocr_conf": result.get("ocr_conf"),
        "best_variant": result.get("best_variant"),
        "best_rot": result.get("best_rot"),
        "crop_found": result.get("crop_found"),
        "glare_pct": round((result.get("glare") or 0) * 100, 1),
        "sharpness": round(result.get("sharpness") or 0, 1),
        "elapsed_sec": result.get("elapsed_sec"),
        "first_80_chars": first_line,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="collected,online,real")
    ap.add_argument("--pattern", default="*")
    ap.add_argument("--out", default="results/ocr_only")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--free-cache-every", type=int, default=5)
    args = ap.parse_args()

    if args.only:
        paths = [Path(p) if Path(p).is_absolute() else PROJECT_ROOT / p for p in args.only]
        paths = [p for p in paths if p.is_file()]
    else:
        dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
        paths = _find_images(dirs, args.pattern)

    if not paths:
        raise SystemExit("no files matched")

    print(f"[ocr-only] {len(paths)} files")

    out_dir = PROJECT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    print("[ocr-only] initializing EasyOCR...")
    reader = get_easyocr_reader(cfg.get("ocr", {}).get("languages", ["en"]))
    print("[ocr-only] ready")

    rows = []
    for i, path in enumerate(paths, 1):
        rel = path.relative_to(PROJECT_ROOT)
        print(f"[ocr-only] {i}/{len(paths)}: {rel}")
        result = _ocr_one(path, reader, cfg)

        out_path = out_dir / (str(rel).replace("/", "__") + ".json")
        out_path.write_text(json.dumps(result, indent=2, default=str))

        row = _summary_row(path, result)
        rows.append(row)

        # print first 100 chars of OCR so you see something live
        preview = (result.get("ocr_text") or "")[:100].replace("\n", " ")
        print(f"  chars={row.get('chars')} conf={row.get('ocr_conf')} | {preview}")

        if i % args.free_cache_every == 0:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    print(f"\n[ocr-only] done — {len(rows)} images")
    print(f"  output:  {out_dir}")
    print(f"  summary: {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
