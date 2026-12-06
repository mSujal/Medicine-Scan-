"""B7: eval_e2e scoring + validate_test_labels correctness.

Does not run the real pipeline. Predictions are injected as plain dicts, so
these tests are fast and deterministic.
"""
import pandas as pd
import pytest

from scripts.eval_e2e import _score


def _labels(rows):
    """Rows: list of dicts with path/truth_usage/truth_brand/pack_id."""
    return pd.DataFrame(rows)


def _preds(specs):
    """Specs: list of (status, brand, use_case) tuples."""
    out = []
    for status, brand, use_case in specs:
        out.append({
            "status": status,
            "brand": brand or "Not identified",
            "use_case": use_case or "Unknown",
            "confidence": 0.9 if status == "success" else 0.0,
            "abstain_reason": None if status == "success" else "stubbed",
        })
    return out


# --------------------------------------------------------------- scoring
def test_perfect_predictions_score_100():
    labels = _labels([
        {"path": "a.jpg", "truth_usage": "fever_pain", "truth_brand": "medomol", "pack_id": "p1"},
        {"path": "b.jpg", "truth_usage": "allergy",    "truth_brand": "allegra", "pack_id": "p2"},
    ])
    preds = _preds([
        ("success", "medomol", "fever_pain"),
        ("success", "allegra", "allergy"),
    ])
    r = _score(preds, labels)
    assert r["usage_accuracy"] == 1.0
    assert r["brand_accuracy"] == 1.0
    assert r["abstain_rate"] == 0.0
    assert r["confidently_wrong_rate"] == 0.0


def test_all_abstain_scores_zero_coverage():
    labels = _labels([
        {"path": "a.jpg", "truth_usage": "fever_pain", "truth_brand": "medomol", "pack_id": "p1"},
    ])
    preds = _preds([("abstain", None, "Uncertain")])
    r = _score(preds, labels)
    assert r["abstain_rate"] == 1.0
    assert r["coverage"] == 0.0
    assert r["confidently_wrong_rate"] == 0.0
    assert r["usage_accuracy"] is None   # no answered rows


def test_confidently_wrong_is_counted():
    labels = _labels([
        {"path": "a.jpg", "truth_usage": "fever_pain", "truth_brand": "medomol", "pack_id": "p1"},
    ])
    preds = _preds([("success", "digene", "gastric_antacid")])   # wrong on both
    r = _score(preds, labels)
    assert r["confidently_wrong_rate"] == 1.0
    assert r["brand_accuracy"] == 0.0
    assert r["usage_accuracy"] == 0.0


def test_per_usage_breakdown_groups_by_truth_usage():
    labels = _labels([
        {"path": "a.jpg", "truth_usage": "fever_pain", "truth_brand": "x", "pack_id": "p1"},
        {"path": "b.jpg", "truth_usage": "fever_pain", "truth_brand": "y", "pack_id": "p2"},
        {"path": "c.jpg", "truth_usage": "allergy",    "truth_brand": "z", "pack_id": "p3"},
    ])
    preds = _preds([
        ("success", "x", "fever_pain"),   # right
        ("success", "y", "allergy"),      # wrong (truth fever_pain)
        ("success", "z", "allergy"),      # right
    ])
    r = _score(preds, labels)
    assert r["per_usage"]["fever_pain"]["n"] == 2
    assert r["per_usage"]["fever_pain"]["accuracy"] == 0.5
    assert r["per_usage"]["allergy"]["n"] == 1
    assert r["per_usage"]["allergy"]["accuracy"] == 1.0