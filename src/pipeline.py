"""predict(front, back, cfg): pure given cfg and the data files (resources are loaded once and cached)."""
import os

import pandas as pd

from src.core.B2_names import load_brand_names
from src.core.B3_composition import build_ingredient_index
from src.core.category import build_ing_cat, category_scores, fit_fallback
from src.core.decision import decide
from src.vision.front import build_front_ref, front_scores, load_front_ref
from src.core.fusion import fuse
from src.text.text_final import run_text_final

_CACHE = {}


def load_resources(cfg):
    p = cfg.get("paths", {})
    prod_csv = p.get("products", "data/products.csv")
    cm_csv = p.get("category_map", "data/category_map.csv")
    lab_csv = p.get("labels", "data/labels.csv")
    ref = p.get("front_ref", "data/front_ref.npz")
    key = (prod_csv, cm_csv, lab_csv, ref)
    if key in _CACHE:
        return _CACHE[key]
    if not os.path.exists(ref):
        build_front_ref(lab_csv, ref)
    prod = pd.read_csv(prod_csv, dtype=str).fillna("")
    cm = pd.read_csv(cm_csv, dtype=str).fillna("")
    res = {
        "brand_names": load_brand_names(prod_csv),
        "sid_disp": dict(zip(prod["strip_id"].str.strip(), prod["brand"])),
        "sid_cat": {s.strip(): (c.strip() or None) for s, c in zip(cm["strip_id"], cm["final"])},
        "index": build_ingredient_index(prod_csv),
        "ing_cat": build_ing_cat(cm_csv),
        "fallback": fit_fallback(cm_csv, cfg.get("seed", 42)),
        "front_ref": load_front_ref(ref),
    }
    _CACHE[key] = res
    return res


def rank_and_decide(t_scores, f_probs, res, cfg):
    fused = fuse(t_scores, f_probs, cfg)
    ranked = sorted(fused.items(), key=lambda x: -x[1])[:5]
    ranked = [(sid, s, res["sid_cat"].get(sid)) for sid, s in ranked]
    return ranked, decide(ranked, cfg)


def predict(front, back, cfg, res=None):
    """front, back: PIL images or None. Scores are heuristic confidences, not calibrated probabilities."""
    res = res or load_resources(cfg)
    T = cfg.get("front", {}).get("temperature", 0.05)
    txt = run_text_final(back, cfg, res["brand_names"], res["index"]) if back is not None else None
    t_scores = {res["brand_names"][n]: s for n, s in txt["scores"].items()} if txt else {}
    f_probs = front_scores(front, res["front_ref"], T) if (front is not None and res["front_ref"]) else {}
    ranked, d = rank_and_decide(t_scores, f_probs, res, cfg)
    disp = lambda sid: res["sid_disp"].get(sid, sid)
    ings = [i["ingredient"] for i in txt["ingredients"]] if txt else []
    ing_scores, ing_src = category_scores(ings, res["ing_cat"], res["fallback"])
    out = {"status": d["status"], "abstain": d["abstain"], "reason": d["reason"],
           "brand": None, "possible_brand": None, "top_candidate": None, "confidence_pct": None, "category": None,
           "category_source": None,
           "alternatives": [(disp(s), round(100 * c, 1)) for s, c, _ in ranked[1:4]],
           "ingredients": ings, "text_top": max(t_scores.values(), default=0.0),
           "front_top": max(f_probs.values(), default=0.0),
           "seconds": txt["seconds"] if txt else 0.0}
    if d["top"] is not None:
        sid, score, cat = d["top"]
        out["confidence_pct"] = round(100 * score, 1)
        out["top_candidate"] = disp(sid)
        if d["status"] == "confident":
            out["brand"] = disp(sid)
        elif d["status"] == "possible":
            out["possible_brand"] = disp(sid)
        if d["status"] in ("confident", "possible"):
            out["category"], out["category_source"] = (cat or "TODO (not labelled)"), "brand label"
    if out["category"] is None and ing_scores:
        out["category"] = max(ing_scores, key=ing_scores.get)
        out["category_source"] = f"ingredients ({ing_src}, weak)"
    return out
