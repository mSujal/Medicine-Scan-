"""Abstain logic on a ranked [(brand, conf, category)] list. Status: confident / possible / abstain."""


def decide(ranked, cfg):
    d = cfg["decision"]
    min_score = d["min_score"]
    possible = d.get("possible_score", min_score)
    if not ranked:
        return {"abstain": True, "status": "abstain", "reason": "no candidates", "top": None}
    top = ranked[0]
    margin = top[1] - (ranked[1][1] if len(ranked) > 1 else 0.0)
    if top[1] < possible:
        return {"abstain": True, "status": "abstain", "reason": "low score", "top": top}
    if margin < d["min_margin"]:
        return {"abstain": True, "status": "abstain", "reason": "low margin", "top": top}
    if top[1] < min_score:
        return {"abstain": True, "status": "possible", "reason": "below confident threshold", "top": top}
    return {"abstain": False, "status": "confident", "reason": "ok", "top": top}
