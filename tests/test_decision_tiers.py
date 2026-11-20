from src.core.decision import decide

CFG = {"decision": {"min_score": 0.9, "possible_score": 0.75, "min_margin": 0.1}}


def test_confident():
    r = decide([("a", 0.95, None), ("b", 0.3, None)], CFG)
    assert r["status"] == "confident" and not r["abstain"]


def test_possible_is_not_an_answer():
    r = decide([("a", 0.82, None), ("b", 0.3, None)], CFG)
    assert r["status"] == "possible" and r["abstain"]


def test_low_score_and_low_margin():
    assert decide([("a", 0.6, None)], CFG)["reason"] == "low score"
    assert decide([("a", 0.95, None), ("b", 0.9, None)], CFG)["reason"] == "low margin"
