"""Frozen text branch: CLAHE psm11 brand pass with early exit over rotations,
then ONE gray psm11 pass at the best rotation for ingredients. Pure: image in, dict out.
Chosen on dev data (not held-out)."""
import copy
import time

import cv2

from src.preprocess.B0_upscale_sharpen import upscale
from src.core.B3_composition import extract_composition
from src.preprocess.ocr_multi import ROT_ORDER, ocr_rotation, text_scores


def run_text_final(img, cfg, brand_names, index, stop_score=0.95, stop_margin=0.1, min_score=0.75):
    t0 = time.perf_counter()
    c = copy.deepcopy(cfg)
    c.setdefault("upscale", {}).setdefault("sharpen", {})["enabled"] = False
    base = upscale(img, c)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(base)
    names = list(brand_names)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=len(ROT_ORDER)) as ex:
        texts = list(ex.map(lambda k: ocr_rotation(clahe, k), ROT_ORDER))
    best, rot_top = {}, {}
    for k, t in zip(ROT_ORDER, texts):
        sc = text_scores(t, names)
        rot_top[k] = max(sc.values(), default=0.0)
        for n, s_ in sc.items():
            best[n] = max(s_, best.get(n, 0.0))
    best_k = max(rot_top, key=lambda k: rot_top[k])  # ties go to the earlier rotation
    gray_text = ocr_rotation(base, best_k)
    all_text = "\n".join(texts + [gray_text])
    cands = [{"name": n, "score": round(s, 3), "strip_id": brand_names[n]}
             for n, s in sorted(best.items(), key=lambda x: -x[1]) if s >= min_score]
    return {"text": all_text, "scores": best, "brand_candidates": cands,
            "ingredients": extract_composition(all_text, index),
            "rotations_used": len(texts), "best_rotation": best_k,
            "seconds": round(time.perf_counter() - t0, 3)}
