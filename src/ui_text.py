"""What the demo should say for a result. Pure: result dict in, banner dict out (no Streamlit)."""
from src.core.messages import abstain_message


def banner(r: dict, has_back: bool, has_front: bool, exp=None, capture_messages=None) -> dict:
    """-> {'level': 'success'|'warning'|'error', 'title': str, 'tips': [str]}"""
    exp = exp or {}
    status = r["status"]
    if status == "confident":
        return {"level": "success", "title": f"{r['brand']}   |   confidence {r['confidence_pct']}%", "tips": []}
    if status == "possible":
        return {"level": "warning",
                "title": f"Possible: {r['possible_brand']} ({r['confidence_pct']}%). Not confirmed. Please check the pack.",
                "tips": []}
    if exp.get("useful_abstain"):
        m = abstain_message(r, has_back, has_front, capture_messages)
        return {"level": "error", "title": m["headline"], "tips": m["tips"]}
    return {"level": "error", "title": f"Not sure ({r.get('reason')}). Try a clearer, upright back photo.", "tips": []}
