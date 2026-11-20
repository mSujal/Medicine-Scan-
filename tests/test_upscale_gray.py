import numpy as np
from src.preprocess.B0_upscale_sharpen import upscale

CFG = {"upscale": {
    "method": "bicubic", "min_long_side": 1600, "max_long_side": 2400,
    "max_scale": 3.0, "sr_models": {}, "sr_scale": 3,
    "sharpen": {"enabled": True, "amount": 0.6, "sigma": 1.2},
}}

def test_bgr_ndarray_becomes_gray():
    img = np.full((100, 200, 3), 128, dtype=np.uint8)
    out = upscale(img, CFG)
    assert out.ndim == 2 and out.dtype == np.uint8

def test_small_image_scaled_by_max_scale():
    img = np.full((100, 200), 128, dtype=np.uint8)
    out = upscale(img, CFG, method="bicubic")
    assert out.shape == (300, 600)  # 3.0x, capped by max_scale

def test_none_keeps_size():
    img = np.full((100, 200), 128, dtype=np.uint8)
    out = upscale(img, CFG, method="none")
    assert out.shape == (100, 200)

def test_large_image_downscaled_to_max():
    img = np.full((1000, 3000), 128, dtype=np.uint8)
    out = upscale(img, CFG, method="none")
    assert max(out.shape) == 2400