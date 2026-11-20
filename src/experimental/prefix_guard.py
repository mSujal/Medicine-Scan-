"""Prefix guard (backlog 7): a brand that is a proper prefix of an ingredient word
('pantop' vs 'pantoprazole') can be matched exactly by a fragment of the ingredient.

Rule (dictionary + text only, no OCR confidence):
  risky  = single-word brand, appears in the text as an EXACT token, is a proper prefix of
           some ingredient alias, and no token in the text reads that full ingredient word.
  action = cap the brand score below the confident tier (still reaches 'possible').
Real pack (brand AND full ingredient word printed) is not flagged. A real pack whose OCR
misses the full ingredient word IS flagged: that is the price of the guard, measure it.
"""
from rapidfuzz.distance import DamerauLevenshtein as DL

from src.matcher import _tokens


def ingredient_aliases(index) -> set:
    """{canonical: {aliases}} -> set of space-free strings."""
    out = set()
    for canon, aliases in index.items():
        for a in set(aliases) | {canon}:
            a = a.replace(" ", "")
            if a:
                out.add(a)
    return out


def prefix_risk(text, name, aliases, parent_sim: float = 0.85):
    """-> None or 'prefix_of_ingredient_no_parent_in_text'."""
    if " " in name.strip() or len(name) < 4:
        return None
    parents = [a for a in aliases if len(a) > len(name) and a.startswith(name)]
    if not parents:
        return None
    toks = _tokens(text)
    if name not in toks:
        return None
    for t in set(toks):
        if len(t) > len(name) and any(DL.normalized_similarity(t, p) >= parent_sim for p in parents):
            return None
    return "prefix_of_ingredient_no_parent_in_text"


def apply_prefix_guard(text, scores: dict, aliases, cap: float = 0.85, parent_sim: float = 0.85):
    """scores {name: score}. -> (new scores, {name: reason}) ; only scores above cap are lowered."""
    out, flagged = dict(scores), {}
    for name, s in scores.items():
        if s <= cap:
            continue
        reason = prefix_risk(text, name, aliases, parent_sim)
        if reason:
            out[name] = cap
            flagged[name] = reason
    return out, flagged