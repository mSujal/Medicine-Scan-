import numpy as np
from PIL import Image

import src.vision.front as fr
import src.pipeline as pl
from src.core.fusion import fuse

CFG = {"fusion": {"w_text": 0.7, "w_img": 0.3},
       "decision": {"min_score": 0.9, "possible_score": 0.75, "min_margin": 0.1}}


def test_front_cannot_lower_text():
    assert fuse({"a": 1.0}, {"a": 0.0}, CFG)["a"] == 1.0


def test_agreement_raises_and_front_only_is_capped():
    assert abs(fuse({"a": 0.8}, {"a": 1.0}, CFG)["a"] - 0.86) < 1e-9
    assert fuse({}, {"a": 1.0}, CFG)["a"] == 0.85


def test_front_scores_softmax(monkeypatch):
    monkeypatch.setattr(fr, "embed_batch", lambda imgs: np.array([[1.0, 0.0]]))
    ref = (np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), ["a", "b"])
    p = fr.front_scores(Image.new("RGB", (4, 4)), ref)
    assert p["a"] > p["b"] and abs(sum(p.values()) - 1) < 1e-6


RES = {"brand_names": {"zoxafen": "r1", "nims": "r2"}, "sid_disp": {"r1": "Zoxafen", "r2": "Nims"},
       "sid_cat": {"r1": "Allergy", "r2": None}, "index": {}, "ing_cat": {}, "fallback": None,
       "front_ref": ("X", ["r1", "r2"])}


def test_predict_text_confident(monkeypatch):
    monkeypatch.setattr(pl, "run_text_final", lambda *a, **k: {
        "scores": {"zoxafen": 1.0, "nims": 0.2}, "ingredients": [], "seconds": 0.1})
    r = pl.predict(None, object(), CFG, res=RES)
    assert r["status"] == "confident" and r["brand"] == "Zoxafen" and r["category"] == "Allergy"


def test_predict_front_only_is_possible(monkeypatch):
    monkeypatch.setattr(pl, "front_scores", lambda *a, **k: {"r1": 0.95, "r2": 0.05})
    r = pl.predict(Image.new("RGB", (4, 4)), None, CFG, res=RES)
    assert r["status"] == "possible" and r["abstain"] and r["brand"] is None
    assert r["possible_brand"] == "Zoxafen"
