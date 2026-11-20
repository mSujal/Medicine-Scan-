"""B4: combine B2 name score with B3 category score into one ranked back-face score."""


def text_confidence(name_cands, cat_scores, brand_cat, cfg):
    """name_cands: [(brand, name_score 0..1)]; cat_scores: {category: 0..1} or None;
    brand_cat: {brand: category or None}. Returns [(brand, conf, category)] sorted desc."""
    t = cfg.get("text", {})
    w = t.get("w_name", 0.7)            # TODO tune on validation
    short_len = t.get("short_len", 4)
    short_min = t.get("short_min_name", 0.9)  # stricter for short names
    out = []
    for name, s in name_cands:
        if len(name) <= short_len and s < short_min:
            continue
        cat = brand_cat.get(name)
        if cat is None or not cat_scores:
            conf = s
        else:
            conf = w * s + (1 - w) * cat_scores.get(cat, 0.0)
        out.append((name, conf, cat))
    return sorted(out, key=lambda x: x[1], reverse=True)