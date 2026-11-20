import numpy as np

import src.text.textbranch as tb
from src.core.text_eval import brand_rank, prf, set_counts

CFG = {"ocr": {"engine": "tesseract"},
       "upscale": {"method": "bicubic", "min_long_side": 100, "max_long_side": 400, "max_scale": 3.0,
                   "sharpen": {"enabled": False, "amount": 0.6, "sigma": 1.2}, "sr_models": {}, "sr_scale": 3}}
INDEX = {"paracetamol": {"paracetamol"}, "chlorpheniramine": {"chlorpheniramine"}}
BRANDS = {"sinex": "r019", "dpain": "r006"}


def test_pipeline_with_fake_ocr(monkeypatch):
    monkeypatch.setattr(tb, "read_text", lambda img, cfg: "SINEX tablet Paracetamol 500 mg")
    out = tb.run_back_text(np.zeros((50, 60), np.uint8), CFG, BRANDS, INDEX)
    assert out["brand_candidates"][0]["strip_id"] == "r019"
    assert [i["ingredient"] for i in out["ingredients"]] == ["paracetamol"]
    assert out["seconds"] >= 0


def test_with_upscale_does_not_mutate():
    c2 = tb.with_upscale(CFG, "lanczos", True)
    assert c2["upscale"]["method"] == "lanczos" and c2["upscale"]["sharpen"]["enabled"] is True
    assert CFG["upscale"]["method"] == "bicubic" and CFG["upscale"]["sharpen"]["enabled"] is False


def test_variant_switch_reaches_upscale(monkeypatch):
    seen = {}
    monkeypatch.setattr(tb, "read_text", lambda img, cfg: seen.setdefault("shape", img.shape) and "")
    tb.run_back_text(np.zeros((50, 60), np.uint8), CFG, BRANDS, INDEX, method="none", sharpen=False)
    assert seen["shape"] == (50, 60)


def test_metrics():
    assert brand_rank([{"name": "a"}, {"name": "b"}], "b") == 2
    assert brand_rank([{"name": "a"}], "z") is None
    assert set_counts({"x", "y"}, {"y", "z"}) == (1, 1, 1)
    assert prf(2, 0, 0) == (1.0, 1.0, 1.0) and prf(0, 0, 0) == (0.0, 0.0, 0.0)