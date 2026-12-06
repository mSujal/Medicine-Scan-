import re
from collections import Counter

import pandas as pd
from rapidfuzz.distance import DamerauLevenshtein as DL
from rapidfuzz import process as rf_process

_SALT_WORDS = {
    "hydrochloride", "dihydrochloride", "hcl", "hydrobromide", "hbr", "sodium",
    "maleate", "sulphate", "sulfate", "sesquihydrate", "potassium", "calcium",
}


LOOK_ALIKE = {
    "cetirizine": {"levocetirizine", "hydroxyzine"},
    "levocetirizine": {"cetirizine"},
    "omeprazole": {"esomeprazole", "pantoprazole", "rabeprazole"},
    "esomeprazole": {"omeprazole", "pantoprazole", "rabeprazole"},
    "pantoprazole": {"omeprazole", "esomeprazole", "rabeprazole"},
    "rabeprazole": {"omeprazole", "esomeprazole", "pantoprazole"},
    "pheniramine": {"chlorpheniramine", "dexchlorpheniramine"},
    "chlorpheniramine": {"pheniramine", "dexchlorpheniramine"},
    "dexchlorpheniramine": {"pheniramine", "chlorpheniramine"},
    "ranitidine": {"famotidine"},
    "famotidine": {"ranitidine"},
    "amoxicillin": {"ampicillin", "cloxacillin", "dicloxacillin", "flucloxacillin"},
    "ampicillin": {"amoxicillin", "cloxacillin", "dicloxacillin", "flucloxacillin"},
    "desloratadine": {"loratadine"},
    "loratadine": {"desloratadine"},
    "mefenamic acid": {"tolfenamic acid"},
    "tolfenamic acid": {"mefenamic acid"},
    "nimesulide": {"nimesulide"},
    "metronidazole": {"ornidazole", "tinidazole", "secnidazole"},
    "ornidazole": {"metronidazole", "tinidazole", "secnidazole"},
    "tinidazole": {"metronidazole", "ornidazole", "secnidazole"},
}

DEFAULT_MIN_MARGIN = 0.06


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

_INDEX_CACHE: dict = {"key": None, "index": None}


def _ref_key(ref_db: pd.DataFrame | None) -> tuple:
    if ref_db is None or ref_db.empty:
        return ("empty",)
    cols = [c for c in ("ingredient", "aliases", "category") if c in ref_db.columns]
    return (len(ref_db),) + tuple(hash(tuple(ref_db[c].astype(str))) for c in cols)


def _get_index(ref_db: pd.DataFrame | None) -> dict:
    key = _ref_key(ref_db)
    if _INDEX_CACHE["key"] != key:
        _INDEX_CACHE["index"] = _build_index(ref_db)
        _INDEX_CACHE["key"] = key
    return _INDEX_CACHE["index"]


def _best_match_per_ingredient(grams: list[str], names: list[str]) -> tuple[float, str, str]:
    if not grams or not names:
        return 0.0, "", ""

    merged = [g.replace(" ", "") for g in grams]
    normalized = [n.replace(" ", "") for n in names]

    best = 0.0
    best_gram = ""
    best_name = ""
    name_lookup = {normalized[i]: names[i] for i in range(len(names))}
    for i, g in enumerate(merged):
        if len(g) < 4:
            continue
        for j, n in enumerate(normalized):
            if len(n) < 4:
                continue
            if g == n:
                if 1.0 > best:
                    best, best_gram, best_name = 1.0, grams[i], name_lookup[n]
            elif len(n) >= 7 and g.startswith(n) and len(g) - len(n) <= 10:
                if 0.95 > best:
                    best, best_gram, best_name = 0.95, grams[i], name_lookup[n]

    if merged and normalized:
        sim = rf_process.cdist(merged, normalized, scorer=DL.normalized_similarity)

        i, j = np_unravel_argmax(sim)
        if i is not None:
            s = float(sim[i, j])
            if s > best:
                best = s
                best_gram = grams[i]
                best_name = name_lookup.get(normalized[j], names[j])
    return best, best_gram, best_name


def np_unravel_argmax(matrix):
    try:
        import numpy as np
    except ImportError:
        return None, None
    if matrix.size == 0:
        return None, None
    flat = int(matrix.argmax())
    i, j = np.unravel_index(flat, matrix.shape)
    return int(i), int(j)


def extract_composition(text: str, ref_db: pd.DataFrame, cfg: dict) -> dict:
    mcfg = (cfg or {}).get("matcher") or {}
    tokens = _tokenize(text or "")
    grams = list(set(_n_grams(tokens, mcfg.get("max_ngram", 3))))
    min_ratio = mcfg.get("min_ratio", 80) / 100.0
    min_margin = mcfg.get("min_margin", DEFAULT_MIN_MARGIN)

    index = _get_index(ref_db)
    scores: dict[str, float] = {}
    evidence: dict[str, list[str]] = {}
    for ing, (names, _) in index.items():
        best, best_gram, best_name = _best_match_per_ingredient(grams, list(names))
        if best >= min_ratio:
            scores[ing] = best
            evidence[ing] = [best_gram, best_name]

    margins: dict[str, float] = {}
    to_drop: set[str] = set()
    for ing, score in list(scores.items()):
        competitors = LOOK_ALIKE.get(ing, set())
        comp_scores = [scores[c] for c in competitors if c in scores]
        if comp_scores:
            best_comp = max(comp_scores)
            margin = score - best_comp
        else:
            margin = 1.0
        margins[ing] = margin
        if comp_scores and margin < min_margin:
            to_drop.add(ing)

            for c in competitors:
                if c in scores:
                    to_drop.add(c)

    found = [a for a in scores
             if a not in to_drop
             and not any(b != a and a in b and b not in to_drop and scores[b] >= scores[a]
                         for b in scores)]

    cats = Counter(index[i][1] for i in found if index[i][1])
    category = cats.most_common(1)[0][0] if cats else "unknown"

    return {
        "ingredients": found,
        "category": category,
        "scores": {i: scores[i] for i in found},
        "margins": {i: margins[i] for i in found},
        "evidence": {i: evidence[i] for i in found},
        "partial_hint": _partial_hint(found, ref_db),
    }


def _partial_hint(found: list[str], ref_db: pd.DataFrame | None) -> list[str]:
    if len(found) != 1 or ref_db is None or ref_db.empty:
        return []
    seed = found[0]
    if "aliases" not in ref_db.columns:
        return []
    seed_rows = ref_db[ref_db["ingredient"].astype(str).str.lower() == seed.lower()]
    if seed_rows.empty:
        return []
    aliases = set()
    for raw in seed_rows["aliases"].fillna(""):
        for a in str(raw).split("|"):
            a = a.strip().lower()
            if a:
                aliases.add(a)
    if not aliases:
        return []

    siblings: list[str] = []
    for _, row in ref_db.iterrows():
        other = str(row["ingredient"]).lower()
        if other == seed:
            continue
        sib_aliases = {a.strip().lower()
                       for a in str(row.get("aliases", "")).split("|") if a.strip()}
        if aliases & sib_aliases:
            siblings.append(other)
    return siblings[:5]
