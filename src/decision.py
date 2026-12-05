from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.text_branch.matcher import _calculate_similarity, _strip_salts, _tokenize


ABSTAIN_THRESHOLD = 0.60
MIN_AGREEMENT = 0.50
BRAND_MIN_SCORE = 0.88
W_SUPPORT, W_OCR = 0.7, 0.3
DEFAULT_SUPPORT, DEFAULT_OCR = 0.8, 0.6


def _norm(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"\d+(\.\d+)?\s*(mg|ml|mcg|gm|g|%|\b)", "", s)
    s = re.sub(r"[^a-z +]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _split_composition(comp_field: str) -> list[str]:
    if not isinstance(comp_field, str) or not comp_field.strip():
        return []
    return [_norm(p) for p in re.split(r"\s*\+\s*", comp_field) if _norm(p)]


def _split_strengths(strength_field: str) -> list[str]:
    if not isinstance(strength_field, str):
        return []
    return [s.strip() for s in re.split(r"\s*\+\s*", strength_field) if s.strip()]


def resolve_composition(ingredients: list[str], ref_db: pd.DataFrame) -> dict[str, str]:
    lookup: dict[str, tuple[str, str]] = {}
    if ref_db is not None and not ref_db.empty:
        for _, row in ref_db.iterrows():
            canon = _norm(row["ingredient"])
            cat = str(row.get("category", "")).strip().lower()
            aliases = ([_norm(a) for a in str(row["aliases"]).split("|")]
                       if pd.notna(row.get("aliases")) else [])
            for name in [canon] + aliases:
                if name:
                    lookup.setdefault(name, (canon, cat))
    out: dict[str, str] = {}
    for ing in ingredients:
        canon, cat = lookup.get(_norm(ing), (_norm(ing), "unknown"))
        out[canon] = cat if cat and cat != "nan" else "unknown"
    return out


def lookup_brand_reference(brand_name: str, brand_db: pd.DataFrame) -> dict | None:
    if brand_db is None or brand_db.empty or not brand_name:
        return None
    key = _norm(brand_name)
    for _, row in brand_db.iterrows():
        aliases = ([_norm(a) for a in str(row["aliases"]).split("|")]
                   if pd.notna(row.get("aliases")) else [])
        if key == _norm(row["brand"]) or key in aliases:
            return {
                "brand": str(row["brand"]),
                "ingredients": _split_composition(row.get("ingredient", "")),
                "strengths": _split_strengths(row.get("strength", "")),
                "category": str(row.get("category", "")).lower().strip(),
            }
    return None


def match_brand_in_text(raw_text: str, brand_db: pd.DataFrame) -> tuple[dict | None, float]:
    if brand_db is None or brand_db.empty or not raw_text:
        return None, 0.0
    toks = _tokenize(raw_text)
    grams = set(toks) | {" ".join(toks[i:i + 2]) for i in range(len(toks) - 1)}
    best_row, best = None, 0.0
    for _, row in brand_db.iterrows():
        names = {_norm(row["brand"])}
        if pd.notna(row.get("aliases")):
            names |= {_norm(a) for a in str(row["aliases"]).split("|")}
        for n in filter(None, names):
            for g in grams:
                sc = _calculate_similarity(g, n)
                if sc > best:
                    best, best_row = sc, row
    if best_row is None or best < BRAND_MIN_SCORE:
        return None, 0.0
    return lookup_brand_reference(str(best_row["brand"]), brand_db), best


def lookup_usage(ingredients: list[str], comp_db: pd.DataFrame) -> str | None:
    if comp_db is None or comp_db.empty or not ingredients:
        return None
    target = {_norm(i) for i in ingredients if i}
    best_score, best_usage = 0.0, None
    for _, row in comp_db.iterrows():
        row_ings = []
        for col in ["short_composition1", "short_composition2",
                    "short_composition3", "short_composition4"]:
            v = row.get(col)
            if pd.notna(v) and str(v).strip():
                row_ings.extend(_split_composition(str(v)))
        row_set = set(row_ings)
        overlap = len(target & row_set)
        if not row_set or overlap == 0:
            continue
        jac = overlap / len(target | row_set)
        if jac > best_score:
            best_score = jac
            best_usage = (str(row.get("usage_prim", "")).strip().lower()
                          or str(row.get("usage", "")).strip().lower() or None)
    return best_usage if best_score >= 0.5 else None


_QTY = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mg|mcg|µg|g|ml|iu)\b", re.I)


def printed_strengths(raw_text: str, ingredients: list[str]) -> dict[str, str]:
    low = (raw_text or "").lower()
    stems = {ing: ing[:6] for ing in ingredients}
    out: dict[str, str] = {}
    for ing, stem in stems.items():
        others = [s for i, s in stems.items() if i != ing]
        for m in re.finditer(re.escape(stem), low):
            window = low[m.end(): m.end() + 70]
            cuts = [window.find(s) for s in others if window.find(s) >= 0]
            q = _QTY.search(window[: min(cuts)] if cuts else window)
            if q:
                out[ing] = f"{q.group(1).replace(',', '.')} {q.group(2).lower()}"
                break
    return out


_GENERIC = {"tablet", "tablets", "capsule", "capsules", "each", "film", "coated",
            "contains", "equivalent", "anhydrous", "ip", "bp", "usp", "eq", "to",
            "uncoated", "sustained", "release", "of", "and"}
_ACTIVE_RE = re.compile(
    r"([a-z][a-z\-]{4,}(?:\s+[a-z][a-z\-]{3,}){0,2}?)\s*(?:[ib]\.?p\.?|u\.?s\.?p\.?)?\s*\.?\s*"
    r"\d+(?:[.,]\d+)?\s*(?:mg|mcg|µg|g|ml|iu)\b")


def possible_other_actives(raw_text: str, found: list[str]) -> list[str]:
    low = (raw_text or "").lower()
    m = re.search(r"contains?\s*[:;\-]?\s*(.{0,300})", low, re.S)
    if not m:
        return []
    seg = re.split(r"excipient|colou?r|dosage|store", m.group(1))[0]
    out: list[str] = []
    for mm in _ACTIVE_RE.finditer(seg):
        words = [w for w in _strip_salts(mm.group(1)).split() if w not in _GENERIC]
        cand = " ".join(words)
        if len(cand) < 5:
            continue
        if any(_calculate_similarity(cand, ing) >= 0.7 or ing[:6] in cand for ing in found):
            continue
        if cand not in out:
            out.append(cand)
    return out


def validate_brand_against_text(brand_ref: dict | None, text_ingredients: list[str]) -> dict:
    if not brand_ref or not text_ingredients:
        return {"agreement": 0.0, "missing_from_text": [], "extra_in_text": []}
    ref_set = {_norm(i) for i in brand_ref["ingredients"]}
    text_set = {_norm(i) for i in text_ingredients}
    if not ref_set:
        return {"agreement": 0.0, "missing_from_text": [], "extra_in_text": []}
    return {
        "agreement": len(ref_set & text_set) / len(ref_set),
        "missing_from_text": sorted(ref_set - text_set),
        "extra_in_text": sorted(text_set - ref_set),
    }


def _text_confidence(text_result: dict, ingredients: list[str]) -> float:
    support = text_result.get("support") or {}
    s = [float(support.get(i, DEFAULT_SUPPORT)) for i in ingredients] or [0.0]
    ocr = text_result.get("ocr_conf")
    ocr = DEFAULT_OCR if ocr is None else float(ocr)
    return W_SUPPORT * (sum(s) / len(s)) + W_OCR * ocr


def make_decision(text_result: dict | None,
                  vision_result: dict | None,
                  ref_db: pd.DataFrame | None,
                  brand_db: pd.DataFrame | None,
                  comp_db: pd.DataFrame | None,
                  cfg: dict | None = None) -> dict:
    dcfg = (cfg or {}).get("decision", {})
    threshold = dcfg.get("abstain_threshold", ABSTAIN_THRESHOLD)

    warnings: list[str] = []
    blockers: list[str] = []
    evidence: dict[str, Any] = {"text_branch": None, "vision_branch": None,
                                "cross_validation": None, "brand_text_match": None}

    # ---- 1. text branch: the main evidence --------------------------------
    raw_text = (text_result or {}).get("raw_text", "") or ""
    text_backend = (text_result or {}).get("backend", "none")
    resolved: dict[str, str] = {}
    text_conf = 0.0
    if text_result and text_result.get("ingredients"):
        resolved = resolve_composition(list(text_result["ingredients"]), ref_db)
        text_conf = _text_confidence(text_result, list(resolved))
        evidence["text_branch"] = {
            "raw_ingredients": list(text_result["ingredients"]),
            "resolved": resolved,
            "backend": text_backend,
            "text_confidence": round(text_conf, 3),
        }
    else:
        warnings.append("text branch found no ingredients")
        blockers.append("no_ingredients_from_text")
    text_ingredients = list(resolved)

    # ---- 2. vision branch: optional ---------------------------------------
    vision_brand, vision_conf, vision_top_k = None, 0.0, []
    if vision_result:
        vision_brand = vision_result.get("brand")
        vision_conf = float(vision_result.get("confidence", 0.0))
        vision_top_k = vision_result.get("top_k", [])
        evidence["vision_branch"] = {"brand": vision_brand,
                                     "confidence": round(vision_conf, 3),
                                     "top_k": vision_top_k}
    vision_ref = lookup_brand_reference(vision_brand or "", brand_db)
    vision_cross = validate_brand_against_text(vision_ref, text_ingredients)
    if vision_ref and text_ingredients and vision_cross["agreement"] < MIN_AGREEMENT:
        warnings.append(
            f"vision brand '{vision_brand}' doesn't match the printed ingredients "
            f"(expects {vision_ref['ingredients']}); ignored")

    # ---- 3. brand: printed name first, vision only if consistent ----------
    brand_ref, brand_score = match_brand_in_text(raw_text, brand_db)
    brand_name, brand_source = None, None
    if brand_ref:
        cross = validate_brand_against_text(brand_ref, text_ingredients)
        evidence["brand_text_match"] = {"brand": brand_ref["brand"],
                                        "score": round(brand_score, 3), **cross}
        if not text_ingredients or cross["agreement"] >= MIN_AGREEMENT:
            brand_name, brand_source = brand_ref["brand"], "text"
        else:
            warnings.append(f"brand '{brand_ref['brand']}' found in text but its "
                            f"ingredients differ from the printed ones; ignored")
    if brand_name is None and vision_ref and text_ingredients \
            and vision_cross["agreement"] >= MIN_AGREEMENT:
        brand_name, brand_source = vision_ref["brand"], "vision (composition-consistent)"
        evidence["cross_validation"] = vision_cross

    # ---- 4. composition, strengths (as printed), use case -----------------
    final_composition = [i.capitalize() for i in text_ingredients]
    strengths = {k.capitalize(): v
                 for k, v in printed_strengths(raw_text, text_ingredients).items()}
    others = possible_other_actives(raw_text, text_ingredients) if text_ingredients else []
    if others:
        warnings.append(f"other ingredients may be present (not in reference list): {others}")

    use_case = lookup_usage(text_ingredients, comp_db)
    if not use_case and resolved:
        cats = []
        for c in resolved.values():
            if c and c != "unknown" and c not in cats:
                cats.append(c)
        use_case = " + ".join(cats) if cats else None
    if not use_case and text_result:
        use_case = text_result.get("category")
    use_case = (use_case or "unknown").capitalize()

    # ---- 5. confidence + abstain ------------------------------------------
    confidence = text_conf
    if brand_source == "text":
        confidence = min(1.0, confidence + 0.10)   # printed brand agrees with printed ingredients

    abstain_reasons: list[str] = []
    if text_ingredients and confidence < threshold:
        abstain_reasons.append(f"confidence {confidence:.2f} below threshold {threshold:.2f}")
    abstain_reasons.extend(blockers)

    final_brand = brand_name.capitalize() if brand_name else "Not identified"
    if abstain_reasons:
        status, abstain_reason = "abstain", "; ".join(abstain_reasons)
        committed = {"brand": "Uncertain", "composition": ["Uncertain"], "use_case": "Uncertain"}
    else:
        status, abstain_reason = "success", None
        committed = {"brand": final_brand, "composition": final_composition,
                     "use_case": use_case}

    return {
        "status": status,
        "abstain_reason": abstain_reason,

        # --- committed output ---
        "brand": committed["brand"],
        "brand_source": brand_source if status == "success" else None,
        "composition": committed["composition"],
        "strengths": strengths if status == "success" else {},
        "uses": resolved if status == "success" else {},
        "other_possible_actives": others if status == "success" else [],
        "use_case": committed["use_case"],
        "confidence": round(confidence, 3),

        # --- raw signal, always present ---
        "vision": {
            "predicted_brand": vision_brand,
            "confidence": round(vision_conf, 3),
            "top_k": vision_top_k,
            "in_reference_db": vision_ref is not None,
            "reference_recipe": (
                {"ingredients": vision_ref["ingredients"],
                 "strengths": vision_ref["strengths"],
                 "category": vision_ref["category"]} if vision_ref else None),
        },
        "text": {
            "ingredients_found": bool(text_ingredients),
            "ingredients": text_ingredients,
            "backend": text_backend,
        },
        "best_guess": {
            "brand": final_brand,
            "vision_confidence": round(vision_conf, 3),
            "composition": final_composition,
            "use_case": use_case,
            "fused_confidence": round(confidence, 3),
        },
        "evidence": evidence,
        "warnings": warnings,
    }
