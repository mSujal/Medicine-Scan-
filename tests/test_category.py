import pandas as pd

from src.core.category import build_ing_cat, category_scores


def test_lookup_only_single_ingredient(tmp_path):
    f = tmp_path / "m.csv"
    pd.DataFrame({"ingredients": ["amoxicillin", "a|b", "x"],
                  "final": ["Antibiotic", "Allergy", ""]}).to_csv(f, index=False)
    assert build_ing_cat(f) == {"amoxicillin": "Antibiotic"}


def test_scores_and_none():
    s, src = category_scores(["amoxicillin"], {"amoxicillin": "Antibiotic"})
    assert s == {"Antibiotic": 1.0} and src == "lookup"
    assert category_scores([], {}, None) == (None, "none")
