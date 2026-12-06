import pandas as pd
import pytest

from src import pipeline
from src.decision import (
    _key, _union_usage_labels, make_decision,
    _UNSUPPORTED_CATEGORIES, _is_supported, resolve_composition,
)


def test_adapt_ref_db_renames_and_keeps_columns():
    raw = pd.DataFrame([
        {"ingredient_id": "paracetamol", "canonical_name": "paracetamol",
         "aliases": "acetaminophen|paracetamol/acetaminophen",
         "usage": "fever_pain", "primary_usage": "fever_pain",
         "supported": True, "strength": "500mg"},
        {"ingredient_id": "chlorpheniramine", "canonical_name": "chlorpheniramine",
         "aliases": "chlorphenamine|chlorpheniramine maleate",
         "usage": "allergy;cough_cold", "primary_usage": "allergy",
         "supported": True, "strength": "4mg"},
    ])
    out = pipeline._adapt_ref_db(raw)
    assert set(["ingredient", "category", "aliases", "usage", "supported"]).issubset(out.columns)
    assert "canonical_name" not in out.columns
    assert "primary_usage" not in out.columns
    assert out.loc[0, "ingredient"] == "paracetamol"
    assert out.loc[1, "category"] == "allergy"
    assert out.loc[1, "usage"] == "allergy;cough_cold"


def test_adapt_ref_db_is_a_noop_on_old_schema():
    old = pd.DataFrame([{"ingredient": "paracetamol", "strength": "500 mg",
                        "category": "fever", "aliases": ""}])
    out = pipeline._adapt_ref_db(old)
    assert list(out.columns) == list(old.columns)
    assert out.iloc[0].to_dict() == old.iloc[0].to_dict()


def test_adapt_brand_db_explodes_and_joins_strength():
    raw = pd.DataFrame([
        {"brand": "decold", "aliases": "decold|decold total", "source": "online",
         "ingredients": "paracetamol+phenylephrine+chlorpheniramine",
         "strengths": "500 mg+5 mg+2 mg",
         "usage_derived_primary": "cough_cold"},
        {"brand": "allegra", "aliases": "allegra", "source": "collected|online",
         "ingredients": "fexofenadine", "strengths": "120 mg",
         "usage_derived_primary": "allergy"},
    ])
    out = pipeline._adapt_brand_db(raw)
    decold = out[out["brand"] == "decold"].reset_index(drop=True)
    assert len(decold) == 3
    assert list(decold["ingredient"]) == ["paracetamol", "phenylephrine", "chlorpheniramine"]
    assert list(decold["strength"]) == ["500 mg", "5 mg", "2 mg"]
    assert decold.loc[0, "category"] == "cough_cold"
    assert decold.loc[0, "sources"] == "online"
    allegra = out[out["brand"] == "allegra"].iloc[0]
    assert allegra["ingredient"] == "fexofenadine"
    assert allegra["strength"] == "120 mg"
    assert allegra["category"] == "allergy"


def test_adapt_brand_db_is_a_noop_on_old_schema():
    old = pd.DataFrame([{"brand": "allegra", "ingredient": "fexofenadine",
                        "strength": "120 mg", "category": "allergy",
                        "aliases": "allegra", "sources": "online"}])
    out = pipeline._adapt_brand_db(old)
    pd.testing.assert_frame_equal(out, old)


REF = pd.DataFrame([
    {"ingredient": "paracetamol",      "category": "fever_pain",  "usage": "fever_pain",
     "aliases": "acetaminophen",       "supported": True},
    {"ingredient": "chlorpheniramine", "category": "allergy",     "usage": "allergy;cough_cold",
     "aliases": "chlorpheniramine maleate", "supported": True},
    {"ingredient": "phenylephrine",    "category": "cough_cold",  "usage": "cough_cold",
     "aliases": "phenylephrine hcl",   "supported": True},
    {"ingredient": "loperamide",       "category": "out_of_scope", "usage": "gastric_antacid",
     "aliases": "",                    "supported": False},
])


def test_union_usage_primary_first():
    primaries = ["fever_pain", "allergy"]
    out = _union_usage_labels(["paracetamol", "chlorpheniramine"], REF, primaries=primaries)
    assert out[:2] == ["fever_pain", "allergy"]
    assert set(out) == {"fever_pain", "allergy", "cough_cold"}
    assert len(out) == len(set(out))


def test_union_usage_without_primaries_falls_back_to_frequency():
    out = _union_usage_labels(["chlorpheniramine", "phenylephrine"], REF, primaries=None)

    assert out[0] == "cough_cold"
    assert set(out) == {"allergy", "cough_cold"}


def test_union_usage_empty_when_usage_column_absent():
    ref_no_usage = REF.drop(columns=["usage"])
    assert _union_usage_labels(["paracetamol"], ref_no_usage) == []


BRANDS = pd.DataFrame([
    {"brand": "decold", "ingredient": "paracetamol",
     "strength": "500 mg", "category": "cough_cold", "aliases": "decold"},
    {"brand": "decold", "ingredient": "phenylephrine",
     "strength": "5 mg", "category": "cough_cold", "aliases": "decold"},
    {"brand": "decold", "ingredient": "chlorpheniramine",
     "strength": "2 mg", "category": "cough_cold", "aliases": "decold"},
])


def _text(ings, raw="", brand_text=""):
    return {"ingredients": list(ings), "category": "unknown", "raw_text": raw,
            "brand_text": brand_text or raw, "backend": "stub",
            "support": {i: 1.0 for i in ings}, "ocr_conf": 0.9}


def test_use_cases_is_superset_of_use_case_and_categories():
    res = make_decision(_text(["paracetamol", "chlorpheniramine"], "paracetamol chlorpheniramine 500 mg"),
                        None, REF, BRANDS, pd.DataFrame(), {"decision": {"abstain_threshold": 0.0}})
    assert res["status"] == "success"
    assert res["use_case"].lower() in [u.lower() for u in res["use_cases"]]

    cats = set(res["uses"].values())
    assert cats.issubset({u for u in res["use_cases"]})

    assert res["use_cases"][0] == "fever_pain"


def test_supported_false_only_abstains_with_not_supported_reason():
    res = make_decision(_text(["loperamide"], "loperamide 2 mg"),
                        None, REF, BRANDS, pd.DataFrame(), {"decision": {"abstain_threshold": 0.0}})
    assert res["status"] == "abstain"
    assert "not supported yet" in (res["abstain_reason"] or "").lower()
    assert res["unsupported_ingredients"] == ["loperamide"]

    assert res["use_case"] == "Uncertain"


def test_supported_false_plus_supported_ingredient_still_answers():
    res = make_decision(_text(["paracetamol", "loperamide"], "paracetamol loperamide"),
                        None, REF, BRANDS, pd.DataFrame(), {"decision": {"abstain_threshold": 0.0}})
    assert res["status"] == "success"
    assert "loperamide" in res["unsupported_ingredients"]
    assert "Paracetamol" in res["composition"]


def test_brand_category_never_leaks_into_use_case():
    text = _text(["paracetamol"], "paracetamol 500 mg decold", brand_text="decold paracetamol 500 mg")
    res = make_decision(text, None, REF, BRANDS, pd.DataFrame(),
                        {"decision": {"abstain_threshold": 0.0}})
    assert res["status"] == "success"
    assert res["use_case"].lower() == "fever_pain"
    assert "cough_cold" not in [u.lower() for u in res["use_cases"]][:1]


def test_is_supported_handles_nan_and_strings():
    assert _is_supported(True) is True
    assert _is_supported(False) is False
    assert _is_supported(None) is True
    assert _is_supported(float("nan")) is True
    assert _is_supported("true") is True
    assert _is_supported("false") is False
    assert _is_supported("no") is False


def test_antibiotic_is_now_supported():
    # Antibiotics are a supported category as of the Dec 2025 update.
    # See src/decision.py: _UNSUPPORTED_CATEGORIES.
    assert "antibiotic" not in _UNSUPPORTED_CATEGORIES

    # And the resolver should map known antibiotics to the "antibiotic" category.
    ref = pd.DataFrame([
        {"ingredient": "metronidazole", "category": "antibiotic",
         "aliases": "", "usage": "antibiotic", "supported": True},
    ])
    out = resolve_composition(["metronidazole"], ref)
    assert out == {"metronidazole": "antibiotic"}