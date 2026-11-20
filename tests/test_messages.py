from src.core.messages import abstain_message


def _r(reason, ings=()):
    return {"reason": reason, "ingredients": list(ings), "top_candidate": "secretbrand"}


def test_front_only():
    m = abstain_message(_r("low score"), has_back=False, has_front=True)
    assert "front photo" in m["headline"] and any("back" in t for t in m["tips"])


def test_low_margin_names_no_brand():
    m = abstain_message(_r("low margin"), True, True)
    assert "equally" in m["headline"]
    assert "secretbrand" not in " ".join([m["headline"], *m["tips"]])


def test_low_score_with_and_without_ingredients():
    a = abstain_message(_r("low score", ["paracetamol"]), True, True)
    assert any("paracetamol" in t and "cannot identify a brand" in t for t in a["tips"])
    b = abstain_message(_r("no candidates"), True, False)
    assert "no brand name" in b["headline"] and any("front photo" in t for t in b["tips"])


def test_capture_messages_come_first():
    m = abstain_message(_r("low score"), True, True, ["retake: blurry"])
    assert m["tips"][0] == "retake: blurry"