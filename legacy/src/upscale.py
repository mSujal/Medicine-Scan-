"""B0: upscale + sharpen a back-face image. Returns grayscale uint8.
Methods: none | bicubic | lanczos | espcn | edsr (the last two need
opencv-contrib-python-headless and a downloaded .pb model). No GAN upscalers.
"""
import cv2
import numpy as np
from PIL import Image

METHODS = ("none", "bicubic", "lanczos", "espcn", "edsr")
_INTERP = {"bicubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}
_sr_cache: dict = {}


def _to_gray(img):
    if isinstance(img, Image.Image):
        img = np.asarray(img.convert("RGB"))
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    arr = np.asarray(img)
    return arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)


def _unsharp(gray, amount, sigma):
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.addWeighted(gray, 1 + amount, blur, -amount, 0)


def _get_sr(method, cfg):
    if not hasattr(cv2, "dnn_superres"):
        raise RuntimeError(
            "cv2.dnn_superres missing. Install: pip uninstall -y opencv-python-headless "
            "&& pip install opencv-contrib-python-headless")
    if method not in _sr_cache:
        u = cfg["upscale"]
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(u["sr_models"][method])
        sr.setModel(method, int(u["sr_scale"]))
        _sr_cache[method] = sr
    return _sr_cache[method]


def upscale(img, cfg: dict, method: str | None = None):
    u = cfg["upscale"]
    method = method or u["method"]
    if method not in METHODS:
        raise ValueError(f"unknown upscale method '{method}', expected one of {METHODS}")
    gray = _to_gray(img)
    h, w = gray.shape
    long_side = max(h, w)

    if long_side > u["max_long_side"]:                      # size cap
        s = u["max_long_side"] / long_side
        gray = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    elif method != "none" and long_side < u["min_long_side"]:
        if method in _INTERP:
            s = min(u["max_scale"], u["min_long_side"] / long_side)
            gray = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=_INTERP[method])
        else:                                               # espcn / edsr
            gray = _get_sr(method, cfg).upsample(gray)

    sh = u.get("sharpen", {})
    if sh.get("enabled"):
        gray = _unsharp(gray, sh["amount"], sh["sigma"])
    return gray
