"""B3: composition extraction. Finds active-ingredient names in OCR text using the same
Damerau-Levenshtein matching as B2, against an ingredient index {canonical: aliases}.
Works without a brand name. Pure functions; I/O only in build_ingredient_index.
"""
import pandas as pd

from src.core.B2_names import name_candidates, norm_name

# Salt / form words removed so 'dextromethorphan hbr' and 'dextromethorphan' are one entry.
# TODO: have your supervisor confirm this list; it is a naming rule, not a medical claim.
SALT_WORDS = {"hydrochloride", "hcl", "sodium", "sesquihydrate", "maleate", "hbr",
              "hydrobromide", "sulphate", "sulfate", "potassium", "tartrate", "besylate"}


def canonical(name: str) -> str:
    words = [w for w in norm_name(name).split(" ") if w and w not in SALT_WORDS]
    return " ".join(words)


def build_ingredient_index(products_csv, reference_csv=None) -> dict[str, set[str]]:
    """{canonical ingredient: {aliases incl. itself}} from products.csv (and reference_db.csv).
    NOTE: ingredients taken from products.csv come from the evaluation packs themselves, so
    text-branch accuracy on those packs is optimistic. Label results accordingly."""
    index: dict[str, set[str]] = {}

    def add(canon, alias):
        if canon:
            index.setdefault(canon, set()).add(canon)
            if alias:
                index[canon].add(alias)

    prod = pd.read_csv(products_csv, dtype=str).fillna("")
    for cell in prod["ingredients"]:
        for ing in cell.split("|"):
            if ing.strip() and ing.strip().upper() != "TODO":
                add(canonical(ing), None)
    if reference_csv is not None:
        ref = pd.read_csv(reference_csv, dtype=str).fillna("")
        for _, r in ref.iterrows():
            c = canonical(r["ingredient"])
            add(c, None)
            for a in r["aliases"].split("|"):
                add(c, canonical(a))
    return index


def near_duplicates(index, threshold: float = 0.85):
    """Pairs of canonical names that are suspiciously similar (likely typos in the CSVs)."""
    from rapidfuzz.distance import DamerauLevenshtein as DL
    keys = sorted(index)
    out = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            s = DL.normalized_similarity(a.replace(" ", ""), b.replace(" ", ""))
            if s >= threshold:
                out.append((a, b, round(s, 3)))
    return out


def extract_composition(text: str, index, min_score: float = 0.8, top_k: int = 12):
    """-> [{'ingredient', 'score', 'matched'}] best first, one entry per canonical ingredient."""
    alias_to_canon = {a: c for c, al in index.items() for a in al}
    found = name_candidates(text, list(alias_to_canon), top_k=10_000, min_score=min_score)
    best: dict[str, dict] = {}
    for f in found:
        c = alias_to_canon[f["name"]]
        if c not in best or f["score"] > best[c]["score"]:
            best[c] = {"ingredient": c, "score": f["score"], "matched": f["matched"]}
    return sorted(best.values(), key=lambda d: (-d["score"], d["ingredient"]))[:top_k]
