#!/usr/bin/env python3
"""
Standalone parallel micro-rotation OCR test.

Runs EasyOCR at multiple small angles in parallel, votes by
database ingredient matches (not OCR confidence).

Usage:
    python tests/parallel_test.py back.jpg
    python tests/parallel_test.py back.jpg --angles "-5,-3,0,3,5"
    python tests/parallel_test.py back.jpg --variants flat,clahe --workers 4
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import easyocr
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.preprocess import prepare_foil, get_ocr_variants, get_hard_variants
from src.text_branch.matcher import extract_composition


def rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image by arbitrary angle (degrees), no crop."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(
        img, M, (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )


def read_easyocr(reader, img: np.ndarray, min_conf: float) -> tuple[str, float]:
    """Run EasyOCR; return (joined text, length-weighted mean confidence)."""
    try:
        res = reader.readtext(
            img, detail=1, paragraph=False,
            canvas_size=max(2560, max(img.shape[:2]))
        )
    except Exception as e:
        return "", 0.0

    lines = [(t.strip(), float(c)) for _, t, c in res if c >= min_conf and t.strip()]
    if not lines:
        return "", 0.0
    total = sum(len(t) for t, _ in lines)
    conf = sum(len(t) * c for t, c in lines) / total
    return " ".join(t for t, _ in lines), conf


def run_ocr_task(args: tuple) -> dict:
    """Single OCR task for parallel execution."""
    reader, variant_name, variant_img, angle, min_conf, ref_db, cfg = args
    rotated = rotate_image(variant_img, angle) if angle != 0 else variant_img
    text, conf = read_easyocr(reader, rotated, min_conf)
    comp = extract_composition(text, ref_db, cfg) if text else {"ingredients": [], "category": "unknown"}
    return {
        "variant": variant_name,
        "angle": angle,
        "text": text,
        "conf": conf,
        "ingredients": set(comp["ingredients"]),
        "category": comp["category"],
        "num_ingredients": len(comp["ingredients"]),
    }


def main():
    ap = argparse.ArgumentParser(description="Parallel micro-rotation OCR test")
    ap.add_argument("image", help="Path to back/foil image")
    ap.add_argument("--config", default="config.yaml", help="Config file")
    ap.add_argument("--angles", default="-10,-5,-3,0,3,5,10", help="Comma-separated angles")
    ap.add_argument("--variants", default="flat,clahe,rgb", help="Comma-separated variants")
    ap.add_argument("--workers", type=int, default=4, help="Parallel workers")
    ap.add_argument("--min-conf", type=float, default=0.10, help="Min OCR line confidence")
    ap.add_argument("--hard", action="store_true", help="Include adaptive variants")
    ap.add_argument("--verbose", action="store_true", help="Print all runs")
    args = ap.parse_args()

    # Load config
    cfg = load_config(args.config)
    ocfg = cfg.get("ocr", {})

    # Load reference DB
    ref_path = Path("data/reference_db.csv")
    ref_db = pd.read_csv(ref_path) if ref_path.exists() else pd.DataFrame()
    if ref_db.empty:
        print("WARNING: data/reference_db.csv missing or empty")
        return 1

    # Parse args
    angles = [float(a.strip()) for a in args.angles.split(",")]
    variant_names = [v.strip() for v in args.variants.split(",")]

    # Load image & preprocess
    print(f"Loading {args.image}...")
    img = Image.open(args.image).convert("RGB")
    rgb, info = prepare_foil(img)
    print(f"  Prep: crop_found={info['crop_found']} glare={info['glare']*100:.1f}% "
          f"sharpness={info['sharpness']:.0f} size={rgb.shape[1]}x{rgb.shape[0]}")

    # Get OCR variants
    variants = get_ocr_variants(rgb)
    if args.hard:
        variants.update(get_hard_variants(variants["flat"]))

    # Filter requested variants
    variants = {k: v for k, v in variants.items() if k in variant_names}
    if not variants:
        print(f"ERROR: No matching variants. Available: {list(get_ocr_variants(rgb).keys())}")
        return 1

    # Initialize EasyOCR reader
    languages = ocfg.get("languages", ["en"])
    gpu = torch.cuda.is_available()
    print(f"Initializing EasyOCR (languages={languages}, gpu={gpu})...")
    reader = easyocr.Reader(languages, gpu=gpu)

    # Build task list
    tasks = []
    for vname, vimg in variants.items():
        for angle in angles:
            tasks.append((reader, vname, vimg, angle, args.min_conf, ref_db, cfg))

    print(f"\nRunning {len(tasks)} OCR tasks ({len(variants)} variants × {len(angles)} angles) "
          f"on {args.workers} workers...")

    # Parallel execution
    start = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_ocr_task, t): t for t in tasks}
        for fut in as_completed(futures):
            results.append(fut.result())
    elapsed = time.perf_counter() - start

    # Sort for consistent output
    results.sort(key=lambda r: (r["variant"], r["angle"]))

    # Voting: score by ingredient count (primary) + agreement (secondary)
    print(f"\n{'='*70}")
    print(f"RESULTS (completed in {elapsed:.1f}s)")
    print(f"{'='*70}")

    # Group by angle for voting
    by_angle = {}
    for r in results:
        by_angle.setdefault(r["angle"], []).append(r)

    print(f"\n{'Angle':>6} | {'Variant':<8} | {'Ing':>3} | {'Conf':>5} | Ingredients")
    print("-" * 70)
    for angle in sorted(by_angle.keys()):
        for r in by_angle[angle]:
            ing_str = ", ".join(sorted(r["ingredients"])) if r["ingredients"] else "(none)"
            print(f"{angle:>6.1f} | {r['variant']:<8} | {r['num_ingredients']:>3} | {r['conf']:.3f} | {ing_str}")

    # Find best by ingredient count
    best = max(results, key=lambda r: (r["num_ingredients"], r["conf"]))

    print(f"\n{'='*70}")
    print(f"BEST RUN: variant={best['variant']} angle={best['angle']:.1f}° "
          f"ingredients={best['num_ingredients']} conf={best['conf']:.3f}")
    print(f"Ingredients: {', '.join(sorted(best['ingredients'])) if best['ingredients'] else '(none)'}")
    print(f"Category: {best['category']}")
    print(f"Text: {best['text'][:200]}{'...' if len(best['text']) > 200 else ''}")

    # Voting across angles (per variant)
    print(f"\n{'='*70}")
    print("VOTING BY ANGLE (sum of ingredients across variants)")
    print(f"{'='*70}")
    angle_scores = {}
    for angle, runs in by_angle.items():
        all_ings = set()
        for r in runs:
            all_ings.update(r["ingredients"])
        angle_scores[angle] = len(all_ings)
        print(f"  Angle {angle:>6.1f}°: {len(all_ings)} unique ingredients → {', '.join(sorted(all_ings)) or '(none)'}")

    best_angle = max(angle_scores, key=angle_scores.get)
    print(f"\n→ Best angle by voting: {best_angle:.1f}° ({angle_scores[best_angle]} ingredients)")

    # Consensus ingredients (appear in >= 2 runs at best angle)
    best_runs = by_angle[best_angle]
    vote_counter = {}
    for r in best_runs:
        for ing in r["ingredients"]:
            vote_counter[ing] = vote_counter.get(ing, 0) + 1
    consensus = [ing for ing, cnt in vote_counter.items() if cnt >= 2]
    print(f"Consensus ingredients (>=2 variants at best angle): {', '.join(sorted(consensus)) or '(none)'}")

    if args.verbose:
        print(f"\n{'='*70}")
        print("ALL RUNS DETAIL")
        print(f"{'='*70}")
        for r in results:
            print(f"\n[variant={r['variant']} angle={r['angle']:.1f}° conf={r['conf']:.3f} ing={r['num_ingredients']}]")
            print(f"  {r['text']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())