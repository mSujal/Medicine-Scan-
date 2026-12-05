import re
from collections import Counter

import pandas as pd
from rapidfuzz.distance import DamerauLevenshtein as DL

_SALT_WORDS = {
    "hydrochloride", "dihydrochloride", "hcl", "hydrobromide", "hbr", "sodium",
    "maleate", "sulphate", "sulfate", "sesquihydrate", "potassium", "calcium",
}


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"(?<=[a-z])0(?=[a-z])", "o", text)
    text = re.sub(r"(?<=[a-z])1(?=[a-z])", "l", text)
    text = re.sub(r"(?<=[a-z])5(?=[a-z])", "s", text)
    text = re.sub(r"[^a-z ]", "", text)
    return text.split()


def _n_grams(tokens: list[str], max_n: int) -> list[str]:
    grams = []
    for n in range(1, max_n + 1):
        for i in range(len(tokens) - n + 1):
            grams.append(" ".join(tokens[i : i + n]))
    return grams


def _strip_salts(name: str) -> str:
    words = [w for w in re.sub(r"[^a-z ]", " ", name.lower()).split()
             if w not in _SALT_WORDS]
    return " ".join(words)


def _calculate_similarity(gram: str, name: str) -> float:
    g = gram.replace(" ", "")
    n = name.replace(" ", "")
    if len(n) < 4 or len(g) < 4:
        return 0.0
    if g == n:
        return 1.0
    if len(n) >= 7 and g.startswith(n) and len(g) - len(n) <= 10:
        return 0.95
    return DL.normalized_similarity(g, n)


def _build_index(ref_db: pd.DataFrame) -> dict:
    index: dict[str, tuple[set, str]] = {}
    if ref_db is None or ref_db.empty:
        return index
    for _, row in ref_db.iterrows():
        ing = str(row["ingredient"]).lower().strip()
        names, cat = index.get(ing, (set(), ""))
        names.add(_strip_salts(ing))
        if pd.notna(row.get("aliases")):
            names.update(_strip_salts(a) for a in str(row["aliases"]).split("|"))
        names.discard("")
        c = str(row.get("category", "")).lower().strip()
        index[ing] = (names, cat or (c if c != "nan" else ""))
    return index


def extract_composition(text: str, ref_db: pd.DataFrame, cfg: dict) -> dict:
    grams = set(_n_grams(_tokenize(text), cfg["matcher"].get("max_ngram", 3)))
    min_ratio = cfg["matcher"].get("min_ratio", 80) / 100.0

    index = _build_index(ref_db)
    scores = {}
    for ing, (names, _) in index.items():
        best = max((_calculate_similarity(g, n) for g in grams for n in names),
                   default=0.0)
        if best >= min_ratio:
            scores[ing] = best

    found = [a for a in scores
             if not any(b != a and a in b and scores[b] >= scores[a] for b in scores)]

    cats = Counter(index[i][1] for i in found if index[i][1])

    return {
        "ingredients": found,
        "category": cats.most_common(1)[0][0] if cats else "unknown",
    }
