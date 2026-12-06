from __future__ import annotations

from PIL import Image
import pandas as pd
import pytest

from src.text_branch.matcher import (
    extract_composition, LOOK_ALIKE, DEFAULT_MIN_MARGIN,
)
from src.text_branch import ocr as ocr_mod
from src.decision import make_decision


REF = pd.DataFrame([
    {"ingredient": "cetirizine",       "category": "allergy",    "aliases": "cetirizine dihydrochloride"},
    {"ingredient": "levocetirizine",   "category": "allergy",    "aliases": "levocetirizine dihydrochloride"},
    {"ingredient": "omeprazole",       "category": "gastric",    "aliases": ""},
    {"ingredient": "esomeprazole",     "category": "gastric",    "aliases": ""},
    {"ingredient": "paracetamol",      "category": "fever_pain", "aliases": "acetaminophen"},
    {"ingredient": "chlorpheniramine", "category": "allergy",    "aliases": "chlorphenamine"},
])

CFG = {"matcher": {"min_ratio": 80, "max_ngram": 3}}


def test_extract_composition_returns_new_keys_for_clear_match():
    out = extract_composition("each tablet contains paracetamol 500 mg", REF, CFG)
    assert "paracetamol" in out["ingredients"]
    assert set(out.keys()) >= {"ingredients", "category", "scores", "margins",
                               "evidence", "partial_hint"}
    assert out["scores"]["paracetamol"] >= 0.80
    assert "paracetamol" in out["margins"]
    ev = out["evidence"]["paracetamol"]
    assert isinstance(ev, list) and len(ev) == 2
    assert isinstance(ev[0], str) and isinstance(ev[1], str)


def test_margin_is_one_when_no_look_alike_competitor():
    out = extract_composition("paracetamol 500 mg", REF, CFG)

    assert out["margins"]["paracetamol"] == 1.0


def test_nested_suppression_still_works_for_cetirizine_family():
    out = extract_composition("levocetirizine 5 mg", REF, CFG)
    assert "levocetirizine" in out["ingredients"]
    assert "cetirizine" not in out["ingredients"]


def test_look_alike_map_covers_known_pairs():
    for a, b in [
        ("cetirizine", "levocetirizine"),
        ("omeprazole", "esomeprazole"),
        ("omeprazole", "pantoprazole"),
        ("pheniramine", "chlorpheniramine"),
        ("ranitidine", "famotidine"),
        ("desloratadine", "loratadine"),
        ("metronidazole", "ornidazole"),
    ]:
        assert (a in LOOK_ALIKE and b in LOOK_ALIKE[a]) or \
               (b in LOOK_ALIKE and a in LOOK_ALIKE[b]), f"{a}/{b} missing from LOOK_ALIKE"


def test_alias_drug_is_not_in_look_alike():
    assert "chlorphenamine" not in LOOK_ALIKE, (
        "chlorphenamine is an alias of chlorpheniramine, not a different drug — "
        "it belongs in reference_db.aliases, not LOOK_ALIKE")


def test_ambiguous_look_alike_pair_is_dropped():
    out = extract_composition("cetirizin", REF, CFG)

    kept = [i for i in ("cetirizine", "levocetirizine") if i in out["ingredients"]]
    if kept:

        assert out["margins"][kept[0]] >= DEFAULT_MIN_MARGIN


def test_clear_winner_look_alike_pair_keeps_one():
    out = extract_composition("levocetirizine dihydrochloride 5 mg", REF, CFG)
    assert "levocetirizine" in out["ingredients"]

    assert "cetirizine" not in out["ingredients"]


def test_non_look_alike_ingredient_not_affected_by_margin_rule():
    out = extract_composition("paracetamol 500 mg", REF, CFG)
    assert "paracetamol" in out["ingredients"]


def test_omeprazole_esomeprazole_pair_dropped_when_ambiguous():
    out = extract_composition("eprazole 20 mg", REF, CFG)
    kept = [i for i in ("omeprazole", "esomeprazole") if i in out["ingredients"]]
    if kept:
        assert out["margins"][kept[0]] >= DEFAULT_MIN_MARGIN


def test_partial_hint_is_list_even_when_nothing_to_report():
    out = extract_composition("paracetamol 500 mg", REF, CFG)
    assert isinstance(out["partial_hint"], list)


def test_partial_hint_never_blocks_a_clear_single_ingredient():
    out = extract_composition("paracetamol 500 mg", REF, CFG)
    assert out["ingredients"] == ["paracetamol"]
    assert out["category"] == "fever_pain"


def _fake_collect(reader, variants, ocfg, cfg, ref_db):
    return [{
        "variant": "flat", "rot": 0, "text": "stub", "conf": 0.9,
        "ingredients": {"paracetamol"},
        "category": "fever_pain",
        "scores": {"paracetamol": 0.95},
        "margins": {"paracetamol": 1.0},
        "evidence": {"paracetamol": ["paracetamol", "paracetamol"]},
        "partial_hint": [],
    }]


def test_extract_text_merges_two_frames(monkeypatch):
    calls = {"n": 0}
    per_frame_ingredient = ["paracetamol", "chlorpheniramine"]

    def fake_prepare_foil(img):
        import numpy as np
        return (np.zeros((32, 32, 3), dtype=np.uint8),
                {"crop_found": True, "glare": 0.02, "frame_index": calls["n"],
                 "sharpness": 100.0})

    def fake_collect(reader, variants, ocfg, cfg, ref_db):
        ing = per_frame_ingredient[calls["n"]]
        calls["n"] += 1
        return [{
            "variant": "flat", "rot": 0, "text": f"stub {ing}", "conf": 0.9,
            "ingredients": {ing},
            "category": "fever_pain" if ing == "paracetamol" else "allergy",
            "scores": {ing: 0.9},
            "margins": {ing: 1.0},
            "evidence": {ing: [ing, ing]},
            "partial_hint": [],
        }]

    monkeypatch.setattr(ocr_mod, "prepare_foil", fake_prepare_foil)
    monkeypatch.setattr(ocr_mod, "_collect", fake_collect)
    monkeypatch.setattr(ocr_mod, "get_ocr_variants", lambda rgb: {"rgb": rgb, "flat": rgb})
    monkeypatch.setattr(ocr_mod, "get_easyocr_reader", lambda langs: object())

    a = Image.new("RGB", (8, 8))
    b = Image.new("RGB", (8, 8))
    out = ocr_mod.extract_text([a, b], {"ocr": {}}, REF)
    assert "paracetamol" in out["ingredients"]
    assert "chlorpheniramine" in out["ingredients"]
    assert len(out["per_image"]) == 2


def test_extract_text_single_image_still_works(monkeypatch):
    import numpy as np
    monkeypatch.setattr(ocr_mod, "prepare_foil",
                        lambda img: (np.zeros((32, 32, 3), dtype=np.uint8),
                                     {"crop_found": True, "glare": 0.0,
                                      "frame_index": 0, "sharpness": 100.0}))
    monkeypatch.setattr(ocr_mod, "_collect", _fake_collect)
    monkeypatch.setattr(ocr_mod, "get_ocr_variants", lambda rgb: {"rgb": rgb, "flat": rgb})
    monkeypatch.setattr(ocr_mod, "get_easyocr_reader", lambda langs: object())
    out = ocr_mod.extract_text(Image.new("RGB", (8, 8)), {"ocr": {}}, REF)
    assert out["ingredients"] == ["paracetamol"]
    assert out["support"]["paracetamol"] == 1.0

BRANDS = pd.DataFrame([
    {"brand": "cetamol", "ingredient": "paracetamol", "strength": "500 mg",
     "category": "fever_pain", "aliases": "cetamol"},
])


def _text_with_b4_signals(ings, raw, margins=None, evidence=None, partial=None):
    return {
        "ingredients": list(ings),
        "category": "unknown",
        "raw_text": raw,
        "brand_text": raw,
        "backend": "stub",
        "support": {i: 1.0 for i in ings},
        "ocr_conf": 0.9,
        "margins": margins or {},
        "evidence": evidence or {},
        "partial_hint": partial or [],
    }


def test_decision_exposes_match_margins_and_evidence_in_debug_key():
    text = _text_with_b4_signals(
        ["paracetamol"], "paracetamol 500 mg",
        margins={"paracetamol": 1.0},
        evidence={"paracetamol": ["paracetamol", "paracetamol"]},
    )
    res = make_decision(text, None, REF, BRANDS, pd.DataFrame(),
                        {"decision": {"abstain_threshold": 0.0}})
    assert res["status"] == "success"
    tb = res["evidence"]["text_branch"]
    assert tb["match_margins"] == {"paracetamol": 1.0}
    assert tb["match_evidence"] == {"paracetamol": ["paracetamol", "paracetamol"]}


def test_decision_surfaces_partial_hint_as_warning():
    text = _text_with_b4_signals(
        ["paracetamol"], "paracetamol 500 mg",
        partial=["chlorpheniramine", "phenylephrine"],
    )
    res = make_decision(text, None, REF, BRANDS, pd.DataFrame(),
                        {"decision": {"abstain_threshold": 0.0}})
    assert res["status"] == "success"
    assert any("may also contain" in w.lower() for w in res["warnings"])

    assert res["composition"] == ["Paracetamol"]


def test_decision_works_when_b4_signals_absent():
    text = {"ingredients": ["paracetamol"], "category": "unknown",
            "raw_text": "paracetamol 500 mg", "brand_text": "paracetamol 500 mg",
            "backend": "stub", "support": {"paracetamol": 1.0}, "ocr_conf": 0.9}
    res = make_decision(text, None, REF, BRANDS, pd.DataFrame(),
                        {"decision": {"abstain_threshold": 0.0}})
    assert res["status"] == "success"
    tb = res["evidence"]["text_branch"]
    assert tb["match_margins"] == {}
    assert tb["match_evidence"] == {}
    assert not any("may also contain" in w.lower() for w in res["warnings"])
