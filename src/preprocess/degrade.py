"""Controlled degradation (SYNTHETIC): blur-mask a share of detected word boxes on a clear back image."""
import cv2
import numpy as np
import pytesseract


def rect_to_orig(k, x, y, w, h, H, W):
    """Rectangle (x, y, w, h) in np.rot90(img, k) coordinates -> (r0, r1, c0, c1) in the original HxW image."""
    k %= 4
    if k == 0:
        return y, y + h, x, x + w
    if k == 1:
        return x, x + w, W - y - h, W - y
    if k == 2:
        return H - y - h, H - y, W - x - w, W - x
    return H - x - w, H - x, y, y + h


def detect_boxes(gray, conf_min=60, min_alnum=3):
    """Word boxes Tesseract reads in any of the 4 orientations -> [(k, x, y, w, h)] in rotated coordinates."""
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    boxes = []
    for k in range(4):
        rot = np.ascontiguousarray(np.rot90(clahe, k))
        d = pytesseract.image_to_data(rot, lang="eng", config="--psm 11",
                                      output_type=pytesseract.Output.DICT)
        for i, txt in enumerate(d["text"]):
            try:
                conf = float(d["conf"][i])
            except (ValueError, TypeError):
                continue
            if conf >= conf_min and sum(ch.isalnum() for ch in txt) >= min_alnum:
                boxes.append((k, int(d["left"][i]), int(d["top"][i]), int(d["width"][i]), int(d["height"][i])))
    return boxes


def degrade(gray, boxes, level_pct, seed, sigma=10):
    """Keep level_pct% of boxes intact, blur the rest. Same seed -> nested damage across levels."""
    H, W = gray.shape
    n = round((100 - level_pct) / 100 * len(boxes))
    order = np.random.RandomState(seed).permutation(len(boxes))[:n]
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    out = gray.copy()
    for j in order:
        k, x, y, w, h = boxes[j]
        r0, r1, c0, c1 = rect_to_orig(k, x, y, w, h, H, W)
        r0, c0 = max(r0, 0), max(c0, 0)
        out[r0:r1, c0:c1] = blurred[r0:r1, c0:c1]
    return out
