"""Weighted fusion keyed by strip_id. Front can raise a score, never lower a text score.
Weights/cap are placeholders to be tuned on validation."""


def fuse(text_scores, front_probs, cfg):
    f = cfg.get("fusion", {})
    wt, wi = f.get("w_text", 0.7), f.get("w_img", 0.3)
    cap = f.get("front_only_cap", 0.85)
    out = {}
    for sid in set(text_scores) | set(front_probs):
        t, i = text_scores.get(sid, 0.0), front_probs.get(sid, 0.0)
        out[sid] = max(t, wt * t + wi * i, cap * i)
    return out
