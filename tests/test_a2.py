import pandas as pd
import pytest

from src.category_map import CANONICAL, canonical_category, is_supported
from src.config import PROJECT_ROOT, load_config
from src.decision import resolve_composition, lookup_usage, make_decision
from src import pipeline


REF_PATH = PROJECT_ROOT / "data" / "ingredients.csv"
COMP_PATH = PROJECT_ROOT / "data" / "composition_usage.csv"


def _missing(values, fn):
    return sorted({v for v in values if isinstance(v, str) and fn(v) == "unknown"})


def test_every_primary_usage_in_ingredients_csv_is_known():
    if not REF_PATH.is_file():
        pytest.skip("ingredients.csv not present")
    df = pd.read_csv(REF_PATH)
    missing = _missing(df["primary_usage"].dropna().unique(), canonical_category)
    assert not missing, (
        f"Add these spellings to _ALIASES in src/category_map.py: {missing}")


def test_every_usage_prim_in_composition_csv_is_known():
    if not COMP_PATH.is_file():
        pytest.skip("composition_usage.csv not present")
    df = pd.read_csv(COMP_PATH)
    missing = _missing(df["usage_prim"].dropna().unique(), canonical_category)
    assert not missing, (
        f"Add these spellings to _ALIASES in src/category_map.py: {missing}")


def test_resolve_composition_returns_only_canonical_ids():
    if not REF_PATH.is_file():
        pytest.skip("ingredients.csv not present")
    ref_df = pipeline._adapt_ref_db(pd.read_csv(REF_PATH))
    out = resolve_composition(["paracetamol", "chlorpheniramine"], ref_df)
    assert set(out.values()).issubset(CANONICAL), out


def test_lookup_usage_returns_canonical_or_none():
    if not COMP_PATH.is_file():
        pytest.skip("composition_usage.csv not present")
    comp_df = pd.read_csv(COMP_PATH)
    result = lookup_usage(["aceclofenac", "paracetamol"], comp_df)
    assert result is None or result in CANONICAL


def test_combined_label_takes_primary():
    assert canonical_category("Fever / Pain + Cold / Cough") == "fever_pain"
    assert canonical_category("Cold / Cough + Fever / Pain") == "cough_cold"
    assert canonical_category("Gastric / Nausea + Fever / Pain") == "gastric_antacid"


def test_unknown_spellings_and_nan_are_safe():
    assert canonical_category("gibberish") == "unknown"
    assert canonical_category(None) == "unknown"
    assert canonical_category(float("nan")) == "unknown"
    assert canonical_category("") == "unknown"
    assert is_supported("Antiseptic") is True
    assert is_supported("other") is False


def test_use_case_in_decision_is_canonical():
    ref_df = pipeline._adapt_ref_db(pd.DataFrame([
        {"canonical_name": "paracetamol", "aliases": "acetaminophen",
         "usage": "fever_pain", "primary_usage": "fever_pain", "supported": True},
    ]))
    text = {"ingredients": ["paracetamol"], "category": "unknown",
            "raw_text": "paracetamol 500 mg", "brand_text": "paracetamol 500 mg",
            "backend": "stub", "support": {"paracetamol": 1.0}, "ocr_conf": 0.9}
    res = make_decision(text, None, ref_df, pd.DataFrame(), pd.DataFrame(),
                        {"decision": {"abstain_threshold": 0.0}})
    assert res["status"] == "success"
    assert res["use_case"].lower() in CANONICAL
    assert set(u.lower() for u in res["use_cases"]).issubset(CANONICAL)
