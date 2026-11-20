import pytest

from scripts.map_categories import propose


@pytest.mark.parametrize("raw,expected", [
    ("allergy", "Allergy"), ("antibiotic", "Antibiotic"), ("gastric", "Gastric / Antacid"),
    ("cough", "Cough / Cold"), ("cold", "Cough / Cold"),
    ("fever|pain", "Fever / Pain relief"), (" fever| pain", "Fever / Pain relief"),
    ("fever/pain", "Fever / Pain relief"),
])
def test_direct_synonyms_map(raw, expected):
    assert propose(raw)[0] == expected


@pytest.mark.parametrize("raw", ["cold?", "inflammation", "pain|inflammation", "diarrhea",
                                 "vitamin deficiency", "TODO", "", "fever|cough"])
def test_everything_else_needs_a_human(raw):
    assert propose(raw)[0] == ""