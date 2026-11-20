import cv2
import numpy as np
from PIL import Image

from src.preprocess.capture_quality import MESSAGES, assess_capture, capture_metrics


def _text_img(w=1200, h=900):
    a = np.full((h, w, 3), 235, np.uint8)
    for i, y in enumerate(range(100, h - 50, 120)):
        cv2.putText(a, f"PANTOP {i} 40 mg", (60, y), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 4)
    return a


def test_blur_lowers_variance():
    sharp = _text_img()
    blur = cv2.GaussianBlur(sharp, (0, 0), 8)
    assert capture_metrics(Image.fromarray(blur))["blur_var"] < 0.2 * capture_metrics(Image.fromarray(sharp))["blur_var"]


def test_glare_share_rises():
    a = _text_img()
    g = a.copy()
    g[100:500, 100:700] = 255
    assert capture_metrics(Image.fromarray(g))["glare_share"] > capture_metrics(Image.fromarray(a))["glare_share"] + 0.1


def test_no_thresholds_never_flags():
    r = assess_capture(Image.fromarray(cv2.GaussianBlur(_text_img(), (0, 0), 20)))
    assert r["issues"] == [] and r["messages"] == []


def test_thresholds_flag_and_messages():
    sharp = Image.fromarray(_text_img())
    blur = Image.fromarray(cv2.GaussianBlur(_text_img(), (0, 0), 8))
    v_sharp = capture_metrics(sharp)["blur_var"]
    t = {"blur_var_min": v_sharp * 0.5, "min_side_px": 2000, "glare_share_max": 0.5}
    r_blur = assess_capture(blur, t)
    assert "blurry" in r_blur["issues"] and "too_small" in r_blur["issues"]
    assert all(m.startswith("retake:") for m in r_blur["messages"])
    r_ok = assess_capture(sharp, {"blur_var_min": v_sharp * 0.5})
    assert r_ok["issues"] == []


def test_metrics_size_independent_of_dtype_mode():
    m = capture_metrics(Image.fromarray(_text_img()).convert("L"))
    assert m["min_side"] == 900 and set(MESSAGES) == {"too_small", "blurry", "glare"}