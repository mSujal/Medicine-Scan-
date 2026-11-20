from src.experimental.prefix_guard import apply_prefix_guard, ingredient_aliases, prefix_risk

INDEX = {"pantoprazole": {"pantoprazole"}, "paracetamol": {"paracetamol"}}
AL = ingredient_aliases(INDEX)


def test_real_pack_brand_and_full_ingredient_not_flagged():
    assert prefix_risk("PANTOP\nPantoprazole tablets IP 40 mg", "pantop", AL) is None


def test_fragment_without_parent_flagged():
    assert prefix_risk("PANTOP tablets 40 mg", "pantop", AL) == "prefix_of_ingredient_no_parent_in_text"


def test_split_fragment_flagged():
    assert prefix_risk("pantop razole 40 mg", "pantop", AL) is not None


def test_fuzzy_match_and_non_prefix_names_not_flagged():
    assert prefix_risk("pantap tablets", "pantop", AL) is None          # not an exact token
    assert prefix_risk("cetamol tablets", "cetamol", AL) is None        # not a prefix of any ingredient
    assert prefix_risk("chymoral forte", "chymoral forte", AL) is None  # multi-word skipped


def test_apply_caps_only_flagged_and_only_above_cap():
    s = {"pantop": 1.0, "cetamol": 1.0, "other": 0.5}
    out, fl = apply_prefix_guard("pantop cetamol", s, AL, cap=0.85)
    assert out == {"pantop": 0.85, "cetamol": 1.0, "other": 0.5} and list(fl) == ["pantop"]
    out2, fl2 = apply_prefix_guard("pantop pantoprazole", s, AL, cap=0.85)
    assert out2 == s and fl2 == {}