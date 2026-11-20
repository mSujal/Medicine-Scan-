"""Tesseract-only OCR over rotations on CLAHE gray, psm 11, early exit. Chosen on dev sweep (not held-out)."""
import copy
import time

import cv2
import numpy as np
import pytesseract

from src.preprocess.B0_upscale_sharpen import upscale
from src.core.B2_names import name_candidates

ROT_ORDER = (0, 1, 3, 2)  # quarter turns; the order is arbitrary


def _score(c):
    s = c.get("score", c.get("similarity"))
    if s is None:
        raise KeyError(f"unknown score key: {list(c)}")
    return float(s)


def text_scores(text, names):
    return {c["name"]: _score(c) for c in
            name_candidates(text, list(names), top_k=len(names), min_score=0.0)}


def scan(texts, names, stop_score=0.95, stop_margin=0.1):
    """texts: iterable (lazy ok), one OCR text per rotation. Stops once one brand is clear.
    -> ({name: best score}, number of texts consumed)"""
    best, n = {}, 0
    for t in texts:
        n += 1
        for name, s in text_scores(t, names).items():
            if s > best.get(name, 0.0):
                best[name] = s
        top = sorted(best.values(), reverse=True)[:2]
        if top and top[0] >= stop_score and (len(top) < 2 or top[0] - top[1] >= stop_margin):
            break
    return best, n


def prep_gray(img, cfg, clip=2.5):
    c = copy.deepcopy(cfg)
    c.setdefault("upscale", {}).setdefault("sharpen", {})["enabled"] = False  # sweep had no sharpen
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(upscale(img, c))


def ocr_rotation(gray, k, psm=11):
    arr = np.ascontiguousarray(np.rot90(gray, k))
    return pytesseract.image_to_string(arr, lang="eng", config=f"--psm {psm}")


def read_back(img, cfg, names, rotations=ROT_ORDER, stop_score=0.95, stop_margin=0.1, psm=11):
    gray = prep_gray(img, cfg)
    texts = []

    def gen():
        for k in rotations:
            t = ocr_rotation(gray, k, psm)
            texts.append(t)
            yield t

    t0 = time.perf_counter()
    scores, n = scan(gen(), names, stop_score, stop_margin)
    return {"text": "\n".join(texts), "scores": scores, "rotations_used": n,
            "seconds": round(time.perf_counter() - t0, 3)}
