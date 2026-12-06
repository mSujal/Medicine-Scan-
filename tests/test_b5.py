"""B5: vision open-set rejection.

Covers:
  * high-similarity single match is accepted
  * low-similarity match is rejected (similarity threshold)
  * ambiguous two-brand match is rejected (margin threshold)
  * reject_reason names which threshold failed
  * rejected vision still allows a text-only answer
  * config.yaml has both threshold keys

No torch, no EasyOCR — _get_embedding and _extract_text are stubbed.
"""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import pipeline
from src.config import load_config
from src.decision import make_decision


# --------------------------------------------------------------- helpers
def _embedding_for(sim_matrix_row: np.ndarray):
    """Return a callable that _get_embedding uses to produce the query embedding."""
    return lambda img, cfg: sim_matrix_row


BRANDS = pd.DataFrame([
    {"brand": "allegra",   "aliases": "allegra"},
    {"brand": "cetamol",   "aliases": "cetamol"},
    {"brand": "pantop",    "aliases": "pantop"},
])


# Two reference rows: allegra embedding and cetamol embedding.
# They are orthogonal so similarity between them is 0.
_E = np.eye(4, dtype=np.float32)
# allegra = [1,0,0,0]; cetamol = [0,1,0,0]; pantop = [0,0,1,0]
_INDEX = np.stack([_E[0], _E[1], _E[2]])
_IDS = np.array(["allegra", "cetamol", "pantop"])


# --------------------------------------------------------------- accept path
def test_high_similarity_single_match_accepted(monkeypatch):
    # Query = allegra exactly -> similarity 1.0, runner-up 0.0, margin 1.0
    monkeypatch.setattr(pipeline, "_get_embedding", _embedding_for(_E[0]))
    out = pipeline._run_vision_branch(
        Image.new("RGB", (8, 8)), BRANDS, _INDEX, _IDS,
        {"vision": {"top_k": 5, "min_similarity": 0.50, "min_margin": 0.05}},
    )
    assert out["accepted"] is True
    assert out["brand"] == "allegra"
    assert out["similarity"] == pytest.approx(1.0)
    assert out["margin"] == pytest.approx(1.0)
    assert out["reject_reason"] is None


# --------------------------------------------------------------- similarity reject
def test_low_similarity_rejected(monkeypatch):
    # Query orthogonal to every reference -> top similarity 0.0 < 0.50
    query = np.array([0, 0, 0, 1], dtype=np.float32)
    monkeypatch.setattr(pipeline, "_get_embedding", _embedding_for(query))
    out = pipeline._run_vision_branch(
        Image.new("RGB", (8, 8)), BRANDS, _INDEX, _IDS,
        {"vision": {"top_k": 5, "min_similarity": 0.50, "min_margin": 0.05}},
    )
    assert out["accepted"] is False
    assert out["brand"] is None
    assert out["confidence"] == 0.0
    assert "similarity" in out["reject_reason"]
    assert "< 0.5" in out["reject_reason"]
    # top_k still returned so we can debug what the closest matches were
    assert len(out["top_k"]) == 3


# --------------------------------------------------------------- margin reject
def test_ambiguous_brands_rejected_by_margin(monkeypatch):
    # Query has equal similarity to allegra and cetamol -> margin ~0 < 0.05
    query = np.array([0.7071, 0.7071, 0.0, 0.0], dtype=np.float32)
    query /= np.linalg.norm(query)
    monkeypatch.setattr(pipeline, "_get_embedding", _embedding_for(query))
    out = pipeline._run_vision_branch(
        Image.new("RGB", (8, 8)), BRANDS, _INDEX, _IDS,
        {"vision": {"top_k": 5, "min_similarity": 0.50, "min_margin": 0.05}},
    )
    assert out["accepted"] is False
    assert out["brand"] is None
    assert "margin" in out["reject_reason"]
    assert out["similarity"] >= 0.50   # margin was the failing threshold


# --------------------------------------------------------------- reject_reason names the failing threshold
def test_reject_reason_distinguishes_similarity_vs_margin(monkeypatch):
    # Bad similarity case
    query_low = np.array([0, 0, 0, 1], dtype=np.float32)
    monkeypatch.setattr(pipeline, "_get_embedding", _embedding_for(query_low))
    low = pipeline._run_vision_branch(
        Image.new("RGB", (8, 8)), BRANDS, _INDEX, _IDS,
        {"vision": {"top_k": 5, "min_similarity": 0.50, "min_margin": 0.05}},
    )
    assert "similarity" in low["reject_reason"]
    assert "margin" not in low["reject_reason"]

    # Bad margin case
    query_tie = np.array([0.7071, 0.7071, 0.0, 0.0], dtype=np.float32)
    query_tie /= np.linalg.norm(query_tie)
    monkeypatch.setattr(pipeline, "_get_embedding", _embedding_for(query_tie))
    tie = pipeline._run_vision_branch(
        Image.new("RGB", (8, 8)), BRANDS, _INDEX, _IDS,
        {"vision": {"top_k": 5, "min_similarity": 0.50, "min_margin": 0.05}},
    )
    assert "margin" in tie["reject_reason"]
    assert "similarity" not in tie["reject_reason"]


# --------------------------------------------------------------- text-only fallback
def test_rejected_vision_still_allows_text_only_answer(monkeypatch):
    # Rejected vision result -> make_decision must still answer from text alone.
    ref_db = pd.DataFrame([
        {"ingredient": "paracetamol", "category": "fever_pain",
         "aliases": "acetaminophen", "usage": "fever_pain", "supported": True},
    ])
    brand_db = pd.DataFrame([
        {"brand": "cetamol", "ingredient": "paracetamol", "strength": "500 mg",
         "category": "fever_pain", "aliases": "cetamol"},
    ])
    # brand name is actually printed in the text — that's what makes brand_source "text"
    text = {"ingredients": ["paracetamol"], "category": "unknown",
            "raw_text": "cetamol 500 mg paracetamol",
            "brand_text": "cetamol paracetamol 500 mg",
            "backend": "stub", "support": {"paracetamol": 1.0}, "ocr_conf": 0.9}
    rejected_vision = {
        "brand": None, "confidence": 0.0, "top_k": [],
        "similarity": 0.2, "margin": 0.0,
        "accepted": False, "reject_reason": "similarity 0.2 < 0.5",
    }
    res = make_decision(text, rejected_vision, ref_db, brand_db, pd.DataFrame(),
                        {"decision": {"abstain_threshold": 0.0}})
    assert res["status"] == "success"
    assert res["brand_source"] == "text"           # brand found from printed text
    assert res["vision"]["accepted"] is False
    assert res["vision"]["reject_reason"] == "similarity 0.2 < 0.5"
# --------------------------------------------------------------- config contract
def test_config_has_vision_thresholds():
    cfg = load_config()
    assert "min_similarity" in cfg["vision"]
    assert "min_margin" in cfg["vision"]
    assert 0.0 < cfg["vision"]["min_similarity"] <= 1.0
    assert 0.0 <= cfg["vision"]["min_margin"] <= 1.0