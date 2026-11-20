"""Small metric helpers for the text branch."""


def brand_rank(cands: list, true_name: str):
    """1-based rank of true_name in candidate list, or None if absent."""
    for i, c in enumerate(cands, 1):
        if c["name"] == true_name:
            return i
    return None


def set_counts(gold: set, pred: set):
    """-> (tp, fp, fn)"""
    return len(gold & pred), len(pred - gold), len(gold - pred)


def prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f
