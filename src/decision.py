"""
Decision layer, ingredient-first.

What is printed on the pack is the evidence. The answer is the list of active
ingredients read from the text, each with its typical use, plus any strength
that is printed right next to the ingredient. Brand and vision are extras:

  * Brand is taken from the OCR text first (brand name printed on the pack).
    The vision brand is used only if its reference composition is consistent
    with the text. It never overrides or blocks the text result.
  * A brand-table composition or strength is never copied into the answer.
    Brand tables can be wrong or outdated, and packs vary.
  * Ingredients NOT in reference_db are flagged ("other_possible_actives")
    so a partial list isn't presented as complete.
  * Ingredients marked supported=False (e.g. loperamide, povidone-iodine,
    methylcobalamin) are recognised but produce an explicit abstain with
    "not supported yet" rather than a nonsense use_case.
  * B4: if only one ingredient of a known combination was matched, the
    partial_hint from the text branch is surfaced as a warning (informational
    only — does not block the answer).
  * A2: all categories are canonical ids via src/category_map. The
    composition_usage.csv fallback (`lookup_usage`) returns canonical ids or
    None, never a raw human label.
  * B5+ (Vision Fallback): if the text branch finds NO ingredients, but the
    vision branch is ACCEPTED (cleared similarity + margin gates), the
    decision layer uses the vision brand's reference composition. The
    confidence is capped, and a warning is appended.

Abstains when: no ingredient was read, every recognised ingredient is
unsupported, or text confidence < decision.abstain_threshold (config.yaml;
ABSTAIN_THRESHOLD below is only the fallback default).
A vision/text disagreement is a warning only.

Inputs:
  text_result   : {ingredients, category, raw_text, backend, support?, ocr_conf?,
                   brand_text?, scores?, margins?, evidence?, partial_hint?}
  vision_result : {brand, confidence, top_k} or None
  ref_db        : ingredient, strength, category, aliases  (also: usage, supported
                  when loaded from ingredients.csv via pipeline._adapt_ref_db)
  brand_db      : brand, ingredient, strength, category, aliases
  comp_db       : composition -> usage table (short_composition1..4, usage*)

Output keys are unchanged from the previous version, plus:
  uses                   {ingredient: category}
  use_cases              [labels]  (union of per-ingredient `usage` fields,
                                    primary-first, secondaries after)
  other_possible_actives [names seen in the "contains" text but not in ref_db]
  unsupported_ingredients [ingredients resolved to an unsupported category]
  vision_only            True if the answer came from the vision-only fallback
  brand_source           "text" | "vision (reference composition)" | None
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from collections import Counter

from src.text_branch.matcher import _calculate_similarity, _strip_salts, _tokenize
from src.category_map import canonical_category


# ===========================================================================
# 0. Policy. These are fallback defaults; config.yaml -> decision.* overrides all of them.
# ===========================================================================
ABSTAIN_THRESHOLD = 0.60
MIN_AGREEMENT = 0.50
BRAND_MIN_SCORE = 0.88
W_SUPPORT, W_OCR = 0.7, 0.3
DEFAULT_SUPPORT, DEFAULT_OCR = 0.8, 0.6

# Categories that mean "the medicine is recognised but we don't support its use".
# NOTE: "antibiotic" has been REMOVED because it is now a supported category.
_UNSUPPORTED_CATEGORIES = {"out_of_scope", "other", "unknown"}


def _params(cfg: dict | None) -> dict:
    """Policy values from cfg["decision"], falling back to the module defaults."""
    d = (cfg or {}).get("decision") or {}
    return {
        "abstain_threshold": float(d.get("abstain_threshold", ABSTAIN_THRESHOLD)),
        "min_agreement": float(d.get("min_agreement", MIN_AGREEMENT)),
        "brand_min_score": float(d.get("brand_min_score", BRAND_MIN_SCORE)),
        "w_support": float(d.get("w_support", W_SUPPORT)),
        "w_ocr": float(d.get("w_ocr", W_OCR)),
        "default_support": float(d.get("default_support", DEFAULT_SUPPORT)),
        "default_ocr": float(d.get("default_ocr", DEFAULT_OCR)),
    }


# ===========================================================================
# 1. Helpers
# ===========================================================================
def _norm(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\([^)]*\)", "", s)
    s = s.split("/")[0]
    s = re.sub(r"\d+(\.\d+)?\s*(mg|ml|mcg|gm|g|%|\b)", "", s)
    s = re.sub(r"[^a-z +]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _key(s: str) -> str:
    return _strip_salts(_norm(s))


def _split_composition(comp_field: str) -> list[str]:
    if not isinstance(comp_field, str) or not comp_field.strip():
        return []
    return [_norm(p) for p in re.split(r"\s*\+\s*", comp_field) if _norm(p)]


def _split_strengths(strength_field: str) -> list[str]:
    if not isinstance(strength_field, str):
        return []
    return [s.strip() for s in re.split(r"\s*\+\s*", strength_field) if s.strip()]


def _split_uses(usage_field: str) -> list[str]:
    """`usage` in ingredients.csv is 'allergy;cough_cold' — split on ';'."""
    if not isinstance(usage_field, str) or not usage_field.strip():
        return []
    return [u.strip().lower() for u in usage_field.split(";") if u.strip()]


def _is_supported(value) -> bool:
    """ingredients.csv 'supported' column: True/False/NaN -> bool. NaN is treated
    as True (older reference_db.csv has no `supported` column and we should not
    silently drop every row of it)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return True
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "unsupported"}
    return bool(value)


# ===========================================================================
# 2. Reference lookups
# ===========================================================================
def resolve_composition(ingredients: list[str], ref_db: pd.DataFrame) -> dict[str, str]:
    """{canonical ingredient: category}. Name and alias lookup, salt-insensitive."""
    lookup: dict[str, tuple[str, str]] = {}
    if ref_db is not None and not ref_db.empty:
        for _, row in ref_db.iterrows():
            canon = _norm(row["ingredient"])
            cat = canonical_category(row.get("category", ""))
            aliases = ([_norm(a) for a in str(row["aliases"]).split("|")]
                       if pd.notna(row.get("aliases")) else [])
            for name in [canon] + aliases:
                if not name:
                    continue
                lookup.setdefault(name, (canon, cat))
                lookup.setdefault(_key(name), (canon, cat))
    out: dict[str, str] = {}
    for ing in ingredients:
        canon, cat = lookup.get(_norm(ing)) or lookup.get(_key(ing)) or (_norm(ing), "unknown")
        out[canon] = cat if cat and cat != "nan" else "unknown"
    return out


def _supported_ingredients(ingredients: list[str], ref_db: pd.DataFrame | None) -> set[str]:
    """Return the set of ingredient keys that are supported=False in ref_db."""
    if ref_db is None or ref_db.empty or "supported" not in ref_db.columns:
        return set()
    unsupported: set[str] = set()
    for _, row in ref_db.iterrows():
        if _is_supported(row.get("supported")):
            continue
        k = _key(row["ingredient"])
        if k:
            unsupported.add(k)
    return unsupported


# ---- usage index (B2) ------------------------------------------------------
_USAGE_INDEX: dict = {"key": None, "index": None}


def _usage_index(ref_db: pd.DataFrame | None) -> dict[str, set[str]]:
    """ingredient key -> set of usage labels from the `usage` column."""
    if ref_db is None or ref_db.empty or "usage" not in ref_db.columns:
        return {}
    fp = (len(ref_db),
          hash(tuple(ref_db["ingredient"].astype(str))),
          hash(tuple(ref_db["usage"].astype(str))))
    if _USAGE_INDEX["key"] != fp:
        idx: dict[str, set[str]] = {}
        for _, row in ref_db.iterrows():
            if pd.isna(row.get("usage")):
                continue
            key = _key(row["ingredient"])
            if not key:
                continue
            idx.setdefault(key, set()).update(_split_uses(str(row["usage"])))
        _USAGE_INDEX["index"] = idx
        _USAGE_INDEX["key"] = fp
    return _USAGE_INDEX["index"]


def _union_usage_labels(ingredients: list[str], ref_db: pd.DataFrame | None,
                        primaries: list[str] | None = None) -> list[str]:
    """Union of per-ingredient `usage` labels, primary-first, then most common, then alpha."""
    if not ingredients:
        return []
    idx = _usage_index(ref_db)
    if not idx:
        return []
    combined: Counter = Counter()
    for ing in ingredients:
        for label in idx.get(_key(ing), ()):
            combined[label] += 1
    if not combined:
        return []
    ordered: list[str] = []
    seen: set[str] = set()
    if primaries:
        for p in primaries:
            if p in combined and p not in seen:
                ordered.append(p)
                seen.add(p)
    for label, _ in combined.most_common():
        if label not in seen:
            ordered.append(label)
            seen.add(label)
    return ordered


def lookup_brand_reference(brand_name: str, brand_db: pd.DataFrame) -> dict | None:
    """Exact brand/alias match (names come from the DB itself)."""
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
                "category": canonical_category(row.get("category", "")),
            }
    return None


def match_brand_in_text(raw_text: str, brand_db: pd.DataFrame,
                        min_score: float = BRAND_MIN_SCORE) -> tuple[dict | None, float]:
    """Find a brand name printed in the OCR text (e.g. 'Allegra')."""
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
    if best_row is None or best < min_score:
        return None, 0.0
    return lookup_brand_reference(str(best_row["brand"]), brand_db), best


def lookup_usage(ingredients: list[str], comp_db: pd.DataFrame) -> str | None:
    """Primary usage for a set of ingredients from the composition->usage table.
    Returns a canonical category id or None.
    """
    if comp_db is None or comp_db.empty or not ingredients:
        return None
    target = {k for k in (_key(i) for i in ingredients if i) if k}
    if not target:
        return None
    best_score: float = 0.0
    best_usages: list[str] = []
    for _, row in comp_db.iterrows():
        row_ings = []
        for col in ["short_composition1", "short_composition2",
                    "short_composition3", "short_composition4"]:
            v = row.get(col)
            if pd.notna(v) and str(v).strip():
                row_ings.extend(_split_composition(str(v)))
        row_set = {k for k in (_key(i) for i in row_ings) if k}
        overlap = len(target & row_set)
        if not row_set or overlap == 0:
            continue
        jac = overlap / len(target | row_set)
        raw = (str(row.get("usage_prim", "")).strip().lower()
               or str(row.get("usage", "")).strip().lower())
        if not raw or raw == "nan":
            continue
        usage = canonical_category(raw)
        if usage == "unknown":
            continue
        if jac > best_score + 1e-9:
            best_score, best_usages = jac, [usage]
        elif abs(jac - best_score) <= 1e-9:
            best_usages.append(usage)
    if best_score < 0.5 or not best_usages:
        return None
    counts = Counter(best_usages)
    return sorted(counts, key=lambda u: (-counts[u], u))[0]


# ===========================================================================
# 3. Read strengths / spot unknown actives from the printed text
# ===========================================================================
_QTY = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mg|mcg|µg|g|ml|iu)\b", re.I)


def printed_strengths(raw_text: str, ingredients: list[str]) -> dict[str, str]:
    """Strength printed right after an ingredient name ('Fexofenadine ... 180 mg')."""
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
    """Names followed by a quantity in the 'contains:' text that aren't in reference_db."""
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


# ===========================================================================
# 4. Cross-validation (informational)
# ===========================================================================
def validate_brand_against_text(brand_ref: dict | None, text_ingredients: list[str]) -> dict:
    if not brand_ref or not text_ingredients:
        return {"agreement": 0.0, "missing_from_text": [], "extra_in_text": []}
    ref_set = {k for k in (_key(i) for i in brand_ref["ingredients"]) if k}
    text_set = {k for k in (_key(i) for i in text_ingredients) if k}
    if not ref_set:
        return {"agreement": 0.0, "missing_from_text": [], "extra_in_text": []}
    return {
        "agreement": len(ref_set & text_set) / len(ref_set),
        "missing_from_text": sorted(ref_set - text_set),
        "extra_in_text": sorted(text_set - ref_set),
    }


def _text_confidence(text_result: dict, ingredients: list[str], p: dict | None = None) -> float:
    p = p or _params(None)
    support = text_result.get("support") or {}
    s = [float(support.get(i, p["default_support"])) for i in ingredients] or [0.0]
    ocr = text_result.get("ocr_conf")
    ocr = p["default_ocr"] if ocr is None else float(ocr)
    return p["w_support"] * (sum(s) / len(s)) + p["w_ocr"] * ocr


# ===========================================================================
# 5. Main entry point
# ===========================================================================
def make_decision(text_result: dict | None,
                  vision_result: dict | None,
                  ref_db: pd.DataFrame | None,
                  brand_db: pd.DataFrame | None,
                  comp_db: pd.DataFrame | None,
                  cfg: dict | None = None) -> dict:
    p = _params(cfg)
    threshold = p["abstain_threshold"]

    warnings: list[str] = []
    blockers: list[str] = []
    evidence: dict[str, Any] = {"text_branch": None, "vision_branch": None,
                                "cross_validation": None, "brand_text_match": None}

    # ---- 1. text branch ----------------------------------------------------
    raw_text = (text_result or {}).get("raw_text", "") or ""
    brand_text = (text_result or {}).get("brand_text") or raw_text
    text_backend = (text_result or {}).get("backend", "none")
    resolved: dict[str, str] = {}
    text_conf = 0.0
    if text_result and text_result.get("ingredients"):
        resolved = resolve_composition(list(text_result["ingredients"]), ref_db)
        text_conf = _text_confidence(text_result, list(resolved), p)
        evidence["text_branch"] = {
            "raw_ingredients": list(text_result["ingredients"]),
            "resolved": resolved,
            "backend": text_backend,
            "text_confidence": round(text_conf, 3),
            "match_margins": dict(text_result.get("margins") or {}),
            "match_evidence": dict(text_result.get("evidence") or {}),
        }
    else:
        warnings.append("text branch found no ingredients")
        # Don't append to blockers yet! Vision might be able to drive the answer.
    text_ingredients = list(resolved)

    # ---- 2. vision branch --------------------------------------------------
    vision_brand, vision_conf, vision_top_k = None, 0.0, []
    if vision_result:
        vision_brand = vision_result.get("brand")
        vision_conf = float(vision_result.get("confidence", 0.0))
        vision_top_k = vision_result.get("top_k", [])
        evidence["vision_branch"] = {"brand": vision_brand,
                                     "confidence": round(vision_conf, 3),
                                     "top_k": vision_top_k,
                                     "accepted": vision_result.get("accepted", True),
                                     "reject_reason": vision_result.get("reject_reason")}
    vision_ref = lookup_brand_reference(vision_brand or "", brand_db)
    vision_cross = validate_brand_against_text(vision_ref, text_ingredients)

    # B5+ Vision-only fallback
    vision_only = False
    if (not text_ingredients and vision_ref
            and (vision_result or {}).get("accepted", False)):
        resolved = {ing: canonical_category(cat)
                    for ing, cat in zip(vision_ref["ingredients"],
                                        [vision_ref["category"]] * len(vision_ref["ingredients"]))}
        text_ingredients = list(resolved)
        vision_only = True
        warnings.append(
            f"Ingredients not readable from the pack; using the reference "
            f"composition for the identified brand '{vision_ref['brand']}' "
            f"({', '.join(vision_ref['ingredients'])}). "
            f"Verify against the printed label.")

    if not text_ingredients:
        blockers.append("no_ingredients_from_text")

    if vision_ref and text_ingredients and not vision_only and vision_cross["agreement"] < p["min_agreement"]:
        warnings.append(
            f"vision brand '{vision_brand}' doesn't match the printed ingredients "
            f"(expects {vision_ref['ingredients']}); ignored")

    # ---- 3. brand: printed name first, vision only if consistent -----------
    brand_ref, brand_score = match_brand_in_text(brand_text, brand_db, p["brand_min_score"])
    brand_name, brand_source = None, None
    if brand_ref:
        cross = validate_brand_against_text(brand_ref, text_ingredients)
        evidence["brand_text_match"] = {"brand": brand_ref["brand"],
                                        "score": round(brand_score, 3), **cross}
        if not text_ingredients or cross["agreement"] >= p["min_agreement"]:
            brand_name, brand_source = brand_ref["brand"], "text"
        else:
            warnings.append(f"brand '{brand_ref['brand']}' found in text but its "
                            f"ingredients differ from the printed ones; ignored")
    if brand_name is None and vision_ref and text_ingredients \
            and vision_cross["agreement"] >= p["min_agreement"]:
        brand_name = vision_ref["brand"]
        brand_source = "vision (reference composition)" if vision_only else "vision (composition-consistent)"
        evidence["cross_validation"] = vision_cross

    # ---- 4. composition, strengths, out-of-scope gate, use cases ----------
    final_composition = [i.capitalize() for i in text_ingredients]
    strengths = {k.capitalize(): v
                 for k, v in printed_strengths(raw_text, text_ingredients).items()}
    others = possible_other_actives(raw_text, text_ingredients) if text_ingredients else []
    if others:
        warnings.append(f"other ingredients may be present (not in reference list): {others}")

    partial = (text_result or {}).get("partial_hint") or []
    if partial:
        warnings.append(f"only one ingredient of a known combination was matched; "
                        f"may also contain: {partial}")

    unsupported_keys = _supported_ingredients(text_ingredients, ref_db)
    unsupported_ingredients = [ing for ing in text_ingredients
                               if _key(ing) in unsupported_keys
                               or resolved.get(ing, "").lower() in _UNSUPPORTED_CATEGORIES]
    supported_ingredients = [ing for ing in text_ingredients
                             if ing not in unsupported_ingredients]
    if text_ingredients and not supported_ingredients:
        blockers.append(
            f"recognised medicine, but its category is not supported yet "
            f"({', '.join(sorted(set(resolved.get(i, 'unknown') for i in unsupported_ingredients)))})")

    primaries: list[str] = []
    for ing in supported_ingredients:
        cat = resolved.get(ing, "").lower()
        if cat and cat != "unknown" and cat not in primaries:
            primaries.append(cat)

    use_case = lookup_usage(supported_ingredients, comp_db)
    if not use_case and primaries:
        use_case = primaries[0]
    if not use_case and text_result:
        use_case = canonical_category(text_result.get("category", ""))
    use_case = (use_case or "unknown").capitalize()

    use_cases = _union_usage_labels(supported_ingredients, ref_db, primaries=primaries)
    if not use_cases and use_case and use_case.lower() != "unknown":
        use_cases = [use_case.lower()]

    # ---- 5. confidence + abstain ------------------------------------------
    confidence = text_conf
    if brand_source == "text":
        confidence = min(1.0, confidence + 0.10)
    elif vision_only:
        confidence = min(vision_conf, 0.65)
        warnings.append(f"confidence capped at {confidence:.2f} because ingredients were not read from the pack.")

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

        "brand": committed["brand"],
        "brand_source": ("vision (reference composition)" if vision_only and status == "success"
                         else (brand_source if status == "success" else None)),
        "vision_only": vision_only,
        "composition": committed["composition"],
        "strengths": strengths if status == "success" else {},
        "uses": resolved if status == "success" else {},
        "use_cases": use_cases if status == "success" else [],
        "other_possible_actives": others if status == "success" else [],
        "unsupported_ingredients": unsupported_ingredients,
        "use_case": committed["use_case"],
        "confidence": round(confidence, 3),

        "vision": {
            "predicted_brand": vision_brand,
            "confidence": round(vision_conf, 3),
            "top_k": vision_top_k,
            "in_reference_db": vision_ref is not None,
            "accepted": evidence["vision_branch"]["accepted"] if evidence["vision_branch"] else None,
            "reject_reason": evidence["vision_branch"]["reject_reason"] if evidence["vision_branch"] else None,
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
            "use_cases": use_cases,
            "fused_confidence": round(confidence, 3),
        },
        "evidence": evidence,
        "warnings": warnings,
    }
