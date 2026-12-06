import pytest
from PIL import Image

from src import pipeline
from src.config import load_config


def _stub_ocr(monkeypatch, per_image):
    monkeypatch.setattr(pipeline, "_extract_text", lambda im, cfg, ref: per_image[id(im)])


def test_gatekeeper_disabled_never_imports_the_model(monkeypatch):
    called = {"n": 0}
    monkeypatch.setattr(pipeline, "_gatekeeper_label", lambda im: called.__setitem__("n", called["n"] + 1))
    a = Image.new("RGB", (8, 8))
    _stub_ocr(monkeypatch, {id(a): {"ingredients": [], "raw_text": ""}})
    cfg = {"gatekeeper": {"enabled": False}, "decision": {}}
    pipeline.predict(a, None, cfg, None, None, None, None)
    assert called["n"] == 0


def test_gatekeeper_disabled_even_if_weights_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "_gatekeeper_label",
                        lambda im: pytest.fail("must not be called"))
    a = Image.new("RGB", (8, 8))
    _stub_ocr(monkeypatch, {id(a): {"ingredients": [], "raw_text": ""}})
    cfg = {"gatekeeper": {"enabled": False}, "decision": {}}

    pipeline.predict(a, None, cfg, None, None, None, None)


def test_gatekeeper_enabled_rejects_junk(monkeypatch):
    monkeypatch.setattr(pipeline, "_gatekeeper_label", lambda im: 2)
    monkeypatch.setattr(pipeline, "_extract_text",
                        lambda *a: pytest.fail("OCR must not run when junk is detected"))
    a = Image.new("RGB", (8, 8))
    cfg = {"gatekeeper": {"enabled": True}, "decision": {}}
    res = pipeline.predict(a, None, cfg, None, None, None, None)
    assert res["status"] == "abstain"
    assert "not look like a medicine" in (res["abstain_reason"] or "").lower()


def test_gatekeeper_enabled_missing_weights_raises(monkeypatch):
    def boom(im):
        raise FileNotFoundError("Gatekeeper weights not found: results/gatekeeper.pth")
    monkeypatch.setattr(pipeline, "_gatekeeper_label", boom)
    a = Image.new("RGB", (8, 8))
    cfg = {"gatekeeper": {"enabled": True}, "decision": {}}
    with pytest.raises(FileNotFoundError):
        pipeline.predict(a, None, cfg, None, None, None, None)


def test_config_has_the_gatekeeper_flag():
    cfg = load_config()
    assert (cfg.get("gatekeeper") or {}).get("enabled") is False, (
        "The gatekeeper must be off until it has been trained and evaluated. "
        "Flip gatekeeper.enabled: true only after scripts/eval_gatekeeper reports "
        "not_medicine recall >= 0.90.")
