"""Capture guidance (backlog 10): cheap photo-quality checks before OCR.

Pure: PIL image in, dict out. Thresholds come from config (text.capture); a threshold
of None means "not calibrated yet": the metric is still reported but never flags.
GLARE_V / GLARE_S are my choice of what counts as a blown-out pixel, not calibrated values.
"""
import cv2
import numpy as np
from PIL import Image

METRIC_SIDE = 1000      # metrics are computed at this long side so photos of any size compare
GLARE_V = 250           # HSV value at or above this ...
GLARE_S = 30            # ... with saturation at or below this = blown-out pixel

MESSAGES = {
    "too_small": "retake: the photo is too small. Move closer so the label fills the frame.",
    "blurry": "retake: the photo is blurry. Hold the phone steady and tap the label to focus.",
    "glare": "retake: strong glare on the pack. Tilt it slightly or move away from the light.",
}


def capture_metrics(img: Image.Image) -> dict:
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    s = METRIC_SIDE / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    small = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    glare = (hsv[..., 2] >= GLARE_V) & (hsv[..., 1] <= GLARE_S)
    return {
        "min_side": int(min(h, w)),
        "blur_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "glare_share": float(glare.mean()),
    }


def assess_capture(img: Image.Image, thresholds: dict | None = None) -> dict:
    """thresholds keys: min_side_px, blur_var_min, glare_share_max (None or missing = skip)."""
    t = thresholds or {}
    m = capture_metrics(img)
    issues = []
    if t.get("min_side_px") is not None and m["min_side"] < t["min_side_px"]:
        issues.append("too_small")
    if t.get("blur_var_min") is not None and m["blur_var"] < t["blur_var_min"]:
        issues.append("blurry")
    if t.get("glare_share_max") is not None and m["glare_share"] > t["glare_share_max"]:
        issues.append("glare")
    return {**m, "issues": issues, "messages": [MESSAGES[i] for i in issues]}
