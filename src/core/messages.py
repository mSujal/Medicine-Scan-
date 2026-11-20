"""Useful abstain messages (backlog 18). Pure: result dict in, {headline, tips} out.

Never names a candidate brand on abstain (a named guess reads as an answer), and never
gives medical advice. Reasons come from src/decision.py: 'no candidates', 'low score', 'low margin'.
"""


def abstain_message(r: dict, has_back: bool, has_front: bool, capture_messages=None) -> dict:
    tips = list(capture_messages or [])
    if not has_back:
        headline = "Not sure: only the front photo was given."
        tips.append("A front photo alone can suggest a pack but cannot confirm it. "
                    "Add a photo of the back, where the brand name is printed.")
        return {"headline": headline, "tips": tips}

    reason = r.get("reason")
    ings = r.get("ingredients") or []
    if reason == "low margin":
        headline = "Not sure: two or more brands matched about equally."
        tips.append("Retake the back photo with the brand name large, sharp and upright.")
    else:  # 'low score', 'no candidates', or anything unexpected
        headline = "Not sure: no brand name could be read from the back photo."
        if ings:
            tips.append("Ingredients were read (" + ", ".join(ings) + "), but ingredients alone "
                        "cannot identify a brand. Retake the photo so the brand name is in frame.")
        else:
            tips.append("Retake the back photo with the brand name in frame, upright and well lit.")
        if not has_front:
            tips.append("Adding a front photo can help a little, but it cannot confirm a pack on its own.")
    return {"headline": headline, "tips": tips}
