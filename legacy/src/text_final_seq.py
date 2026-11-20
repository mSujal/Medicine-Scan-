"""Frozen text branch: CLAHE psm11 brand pass with early exit over rotations,
then ONE gray psm11 pass at the best rotation for ingredients. Pure: image in, dict out.
Chosen on dev data (not held-out)."""
import copy
import time

import cv2

from src.B0_upscale_sharpen import upscale
from src.B3_composition import extract_composition
from src.ocr_multi import ROT_ORDER, ocr_rotation, text_scores


def run_text_final(img, cfg, brand_names, index, stop_score=0.95, stop_margin=0.1, min_score=0.75):
    t0 = time.perf_counter()
    c = copy.deepcopy(cfg)
    c.setdefault("upscale", {}).setdefault("sharpen", {})["enabled"] = False
    base = upscale(img, c)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(base)
    names = list(brand_names)
    best, texts, rot_top = {}, [], {}
    for k in ROT_ORDER:
        t = ocr_rotation(clahe, k)
        texts.append(t)
        sc = text_scores(t, names)
        rot_top[k] = max(sc.values(), default=0.0)
        for n, s in sc.items():
            best[n] = max(s, best.get(n, 0.0))
        top = sorted(best.values(), reverse=True)[:2]
        if top and top[0] >= stop_score and (len(top) < 2 or top[0] - top[1] >= stop_margin):
            break
    best_k = max(rot_top, key=lambda k: rot_top[k])  # ties go to the earlier rotation
    gray_text = ocr_rotation(base, best_k)
    all_text = "\n".join(texts + [gray_text])
    cands = [{"name": n, "score": round(s, 3), "strip_id": brand_names[n]}
             for n, s in sorted(best.items(), key=lambda x: -x[1]) if s >= min_score]
    return {"text": all_text, "scores": best, "brand_candidates": cands,
            "ingredients": extract_composition(all_text, index),
            "rotations_used": len(texts), "best_rotation": best_k,
            "seconds": round(time.perf_counter() - t0, 3)}
