import numpy as np
import pytest

from src.preprocess.B0_upscale_sharpen import upscale

BASE = {"upscale": {"method": "bicubic", "min_long_side": 1600, "max_long_side": 2400,
                    "max_scale": 3.0, "sharpen": {"enabled": False, "amount": 0.6, "sigma": 1.2},
                    "sr_models": {}, "sr_scale": 3}}


def _img(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w), dtype=np.uint8)


def test_none_keeps_size():
    assert upscale(_img(300, 400), BASE, "none").shape == (300, 400)


@pytest.mark.parametrize("m", ["bicubic", "lanczos"])
def test_scale_up_limited_by_max_scale(m):
    out = upscale(_img(300, 400), BASE, m)
    assert out.shape == (900, 1200) and out.dtype == np.uint8


def test_large_image_is_capped():
    assert upscale(_img(2000, 3000), BASE, "bicubic").shape == (1600, 2400)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        upscale(_img(100, 100), BASE, "gan")


def test_sharpen_changes_pixels():
    cfg = {"upscale": {**BASE["upscale"], "sharpen": {"enabled": True, "amount": 0.6, "sigma": 1.2}}}
    im = _img(300, 400)
    assert not np.array_equal(upscale(im, cfg, "none"), im)