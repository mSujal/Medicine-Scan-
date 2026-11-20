"""Category score from extracted ingredients. Lookup comes ONLY from decided single-ingredient packs."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def build_ing_cat(category_map_csv):
    df = pd.read_csv(category_map_csv, dtype=str).fillna("")
    df = df[df["final"].str.strip() != ""]
    out = {}
    for ing, cat in zip(df["ingredients"], df["final"].str.strip()):
        parts = [p.strip().lower() for p in ing.split("|") if p.strip()]
        if len(parts) == 1:
            out[parts[0]] = cat
    return out


def fit_fallback(category_map_csv, seed=42):
    df = pd.read_csv(category_map_csv, dtype=str).fillna("")
    df = df[df["final"].str.strip() != ""]
    X = df["ingredients"].str.replace("|", " ", regex=False).str.lower()
    pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
                         LogisticRegression(max_iter=2000, random_state=seed))
    return pipe.fit(X, df["final"].str.strip())


def category_scores(ingredients, ing_cat, fallback=None):
    """ingredients: list of canonical names. -> ({category: score 0..1} or None, source)."""
    hits = [ing_cat[i] for i in ingredients if i in ing_cat]
    if hits:
        return {c: hits.count(c) / len(hits) for c in set(hits)}, "lookup"
    if fallback is not None and ingredients:
        p = fallback.predict_proba([" ".join(ingredients)])[0]
        return dict(zip(fallback.classes_, p)), "fallback_model"
    return None, "none"
