from src.core.B2_names import load_brand_names, name_candidates, norm_name

NAMES = ["paracetamol", "pheniramine", "chlorpheniramine", "pantoprazole", "sinex", "dpain", "set"]


def top(text, names=NAMES):
    c = name_candidates(text, names)
    return c[0]["name"] if c else None


def test_norm_name():
    assert norm_name("D-Pain") == "dpain"
    assert norm_name("Neuro B Forte") == "neuro b forte"


def test_ocr_digit_confusion_is_repaired():
    assert top("PARACETAM0L 500 mg") == "paracetamol"


def test_exact_brand_scores_one():
    c = name_candidates("tablet SINEX strip", NAMES)
    assert c[0]["name"] == "sinex" and c[0]["score"] == 1.0


def test_truncated_read_still_found():
    assert top("each tablet contains pantopra") == "pantoprazole"


def test_chlorpheniramine_does_not_trigger_pheniramine():
    names = [c["name"] for c in name_candidates("chlorpheniramine maleate 4 mg", NAMES)]
    assert names[0] == "chlorpheniramine" and "pheniramine" not in names


def test_short_names_never_matched_and_scores_bounded():
    c = name_candidates("set of tablets paracetamol", NAMES)
    assert all(x["name"] != "set" for x in c)
    assert all(0.0 <= x["score"] <= 1.0 for x in c)


def test_nothing_found_returns_empty():
    assert name_candidates("lorem ipsum dolor", NAMES) == []


def test_load_brand_names(tmp_path):
    p = tmp_path / "p.csv"
    p.write_text("strip_id,brand\nr1,D-Pain\nr2,sinex\n")
    assert load_brand_names(p) == {"dpain": "r1", "sinex": "r2"}