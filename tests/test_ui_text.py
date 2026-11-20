from src.ui_text import banner


def _r(status, **kw):
    r = {"status": status, "brand": "cetamol", "possible_brand": "cetamol", "confidence_pct": 97,
         "reason": "low score", "ingredients": []}
    r.update(kw)
    return r


def test_confident_and_possible():
    b = banner(_r("confident"), True, True)
    assert b["level"] == "success" and "cetamol" in b["title"] and "97%" in b["title"]
    p = banner(_r("possible"), True, True)
    assert p["level"] == "warning" and "Not confirmed" in p["title"]


def test_abstain_old_message_when_flag_off():
    b = banner(_r("abstain"), True, True)
    assert b["level"] == "error" and "low score" in b["title"] and b["tips"] == []


def test_abstain_useful_message_when_flag_on():
    b = banner(_r("abstain"), True, True, exp={"useful_abstain": True}, capture_messages=["retake: blurry"])
    assert "no brand name" in b["title"] and b["tips"][0] == "retake: blurry"
    assert "cetamol" not in " ".join([b["title"], *b["tips"]])


def test_abstain_front_only():
    b = banner(_r("abstain"), False, True, exp={"useful_abstain": True})
    assert "front photo" in b["title"]