"""B2: name correction + completion. Damerau-Levenshtein similarity of OCR n-grams against a
name dictionary (brands from products.csv, optionally ingredient names). Returns ranked
candidates with scores in [0, 1]. Pure functions, no I/O except load_brand_names.
"""
import re

import pandas as pd
from rapidfuzz.distance import DamerauLevenshtein as DL

from src.matcher import _ngrams, _tokens


def norm_name(name: str) -> str:
    """'D-Pain' -> 'dpain', 'Neuro B Forte' -> 'neuro b forte' (letters and spaces only)."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", name.lower().replace("-", ""))).strip()


def _sim(gram: str, name: str) -> float:
    g, n = gram.replace(" ", ""), name.replace(" ", "")
    s = DL.normalized_similarity(g, n)
    if 5 <= len(g) < len(n):                      # truncated read, e.g. 'pantopra' for 'pantoprazole'
        cov = len(g) / len(n)
        if cov >= 0.5 and DL.normalized_similarity(g, n[:len(g)]) >= 0.9:
            s = max(s, 0.7 + 0.2 * cov)
    return s


def name_candidates(text: str, names, top_k: int = 5, min_score: float = 0.75,
                    min_len: int = 4, max_ngram: int = 3):
    """-> [{'name', 'score', 'matched'}] best first. Names shorter than min_len are never
    matched (too many false hits); they must be identified by other evidence."""
    tokens = _tokens(text)
    best: dict[str, tuple[float, str]] = {}
    for gram in _ngrams(tokens, max_ngram):
        if len(gram.replace(" ", "")) < min_len:
            continue
        for name in names:
            if len(name.replace(" ", "")) < min_len:
                continue
            s = _sim(gram, name)
            if s >= min_score and s > best.get(name, (0.0, ""))[0]:
                best[name] = (s, gram)
    out = [{"name": n, "score": round(s, 4), "matched": g} for n, (s, g) in best.items()]
    out.sort(key=lambda d: (-d["score"], -len(d["name"]), d["name"]))
    return out[:top_k]


def load_brand_names(products_csv) -> dict[str, str]:
    """{normalised brand: strip_id} from products.csv."""
    df = pd.read_csv(products_csv, dtype=str).fillna("")
    return {norm_name(b): s.strip() for b, s in zip(df["brand"], df["strip_id"]) if norm_name(b)}
