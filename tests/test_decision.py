from src.core.B4_confidence import text_confidence
from src.core.decision import decide

CFG = {"text": {"w_name": 0.7, "short_len": 4, "short_min_name": 0.9},
       "decision": {"min_score": 0.5, "min_margin": 0.1}}

def test_short_name_needs_high_score():
    r = text_confidence([("nims", 0.8)], None, {}, CFG)
    assert r == []

def test_short_name_passes_when_strong():
    r = text_confidence([("nims", 0.95)], None, {}, CFG)
    assert r[0][0] == "nims"

def test_category_agreement_raises_score():
    base = text_confidence([("abc long", 0.8)], None, {"abc long": "Allergy"}, CFG)[0][1]
    boosted = text_confidence([("abc long", 0.8)], {"Allergy": 1.0}, {"abc long": "Allergy"}, CFG)[0][1]
    assert boosted > base

def test_todo_category_falls_back_to_name_score():
    r = text_confidence([("abc long", 0.8)], {"Allergy": 1.0}, {"abc long": None}, CFG)
    assert r[0][1] == 0.8

def test_abstain_cases():
    assert decide([], CFG)["abstain"]
    assert decide([("a", 0.4, None)], CFG)["reason"] == "low score"
    assert decide([("a", 0.7, None), ("b", 0.65, None)], CFG)["reason"] == "low margin"
    assert not decide([("a", 0.9, None), ("b", 0.3, None)], CFG)["abstain"]