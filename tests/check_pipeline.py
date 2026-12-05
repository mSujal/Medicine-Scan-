"""
Terminal checker for MediScan. Run from the project root (the folder that
contains src/ and data/).

  Full pipeline (text + vision + decision):
      python check.py front.jpg back.jpg
      python check.py back.jpg                  # one image: text only, vision is skipped

  OCR only (no vision model loaded, no decision layer):
      python check.py back.jpg --ocr-only

  Look at what preprocessing feeds the OCR, and the text per variant:
      python check.py back.jpg --ocr-only --debug-dir debug_out

  Just the upload quality check (glare / blur), no OCR:
      python check.py back.jpg --quality

Options:
  --no-fast     full variants x rotations grid (slower)
  --hard        always add adaptive / inverted-adaptive variants
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _load(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def _timed(label, fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    print(f"[{label}: {time.perf_counter() - t:.2f}s]")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="one or two image paths")
    ap.add_argument("--ocr-only", action="store_true")
    ap.add_argument("--quality", action="store_true")
    ap.add_argument("--debug-dir", help="save crop + variants + per-variant OCR text here")
    ap.add_argument("--no-fast", action="store_true")
    ap.add_argument("--hard", action="store_true")
    args = ap.parse_args()

    if len(args.images) > 2:
        ap.error("give one or two images")

    # ---------------- quality check only ----------------
    if args.quality:
        from src.preprocess import check_quality
        for p in args.images:
            print(p, json.dumps(check_quality(_load(p)), indent=2))
        return

    from src.config import load_config
    cfg = load_config()
    ocr_cfg = cfg.setdefault("ocr", {})
    if args.no_fast:
        ocr_cfg["fast_orientation"] = False
    if args.hard:
        ocr_cfg["hard_mode"] = True

    # ---------------- OCR only ----------------
    if args.ocr_only:
        from src.text_branch.ocr import extract_raw_text, extract_text

        ref_path = Path("data/reference_db.csv")
        ref_db = pd.read_csv(ref_path) if ref_path.exists() else pd.DataFrame()
        if ref_db.empty:
            print("WARNING: data/reference_db.csv missing or empty: nothing can match.")

        for p in args.images:
            img = _load(p)
            print(f"\n=== {p} ===")
            res = _timed("extract_text", extract_text, img, cfg, ref_db)
            print(f"ingredients : {res['ingredients']}")
            print(f"category    : {res['category']}")
            print(f"backend     : {res['backend']}")
            print(f"crop_found  : {res.get('crop_found')}  "
                  f"glare: {res.get('glare', 0) * 100:.1f}%  "
                  f"sharpness: {res.get('sharpness', 0):.0f}")
            print(f"raw_text    : {res['raw_text']!r}")

            if args.debug_dir:
                out = Path(args.debug_dir) / Path(p).stem
                out.mkdir(parents=True, exist_ok=True)
                raw = _timed("extract_raw_text", extract_raw_text, img, cfg)
                Image.fromarray(raw["deskewed"]).save(out / "crop.png")
                for name, arr in raw["variants"].items():
                    Image.fromarray(arr).save(out / f"variant_{name}.png")
                (out / "text_by_variant.json").write_text(
                    json.dumps(raw["easyocr_by_variant"], indent=2, ensure_ascii=False))
                print(f"best rotation: {raw['best_rotation']}°")
                for name, txt in raw["easyocr_by_variant"].items():
                    print(f"  [{name:12s}] {txt!r}")
                print(f"debug files -> {out}/")
        return

    # ---------------- full pipeline ----------------
    from src.pipeline import predict_from_paths

    path_a = args.images[0]
    path_b = args.images[1] if len(args.images) == 2 else None
    result = _timed("predict", predict_from_paths, path_a, path_b)
    print(json.dumps(result, indent=2, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
