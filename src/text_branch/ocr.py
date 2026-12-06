from __future__ import annotations

from collections import Counter

import easyocr
import numpy as np
from PIL import Image

from src.preprocess import get_hard_variants, get_ocr_variants, prepare_foil
from src.text_branch.matcher import extract_composition

_easy_reader = None

_BASE = ["rgb", "flat", "clahe"]
_HARD = ["adaptive", "adaptive_inv"]


def get_easyocr_reader(languages):
    global _easy_reader
    if _easy_reader is None:
        print("Initializing EasyOCR...")
        try:
            import torch
            gpu = torch.cuda.is_available()
        except Exception:
            gpu = False
        _easy_reader = easyocr.Reader(languages, gpu=gpu)
    return _easy_reader


def _read(reader, img: np.ndarray, min_conf: float) -> tuple[str, float]:
    try:
        res = reader.readtext(img, detail=1, paragraph=False,
                              canvas_size=max(2560, max(img.shape[:2])))
    except Exception as e:
        print(f"  [easyocr] failed: {e}")
        return "", 0.0

    lines = [(t.strip(), float(c)) for _, t, c in res if c >= min_conf and t.strip()]
    if not lines:
        return "", 0.0
    total = sum(len(t) for t, _ in lines)
    conf = sum(len(t) * c for t, c in lines) / total
    return " ".join(t for t, _ in lines), conf


def _run(reader, img, variant, rot, ocfg, cfg, ref_db) -> dict:
    rotated = np.ascontiguousarray(np.rot90(img, rot // 90)) if rot else img
    text, conf = _read(reader, rotated, ocfg.get("min_conf", 0.10))
    if text:
        comp = extract_composition(text, ref_db, cfg)
    else:
        comp = {"ingredients": [], "category": "unknown",
                "scores": {}, "margins": {}, "evidence": {}, "partial_hint": []}
    return {
        "variant": variant, "rot": rot, "text": text, "conf": conf,
        "ingredients": set(comp["ingredients"]),
        "category": comp["category"],
        "scores": comp.get("scores", {}),
        "margins": comp.get("margins", {}),
        "evidence": comp.get("evidence", {}),
        "partial_hint": comp.get("partial_hint", []),
    }


def _quick_key(r: dict) -> tuple:
    return (len(r["ingredients"]), r["conf"])


def _collect(reader, variants, ocfg, cfg, ref_db) -> list[dict]:
    rots = list(ocfg.get("rotations", [0, 90, 180, 270]))
    hard = ocfg.get("hard_mode", False)
    names = _BASE + (_HARD if hard else [])
    if hard:
        variants.update(get_hard_variants(variants["flat"]))

    def go(ns, rs):
        return [_run(reader, variants[n], n, r, ocfg, cfg, ref_db) for n in ns for r in rs]

    if ocfg.get("fast_orientation", True) and len(rots) > 1:
        runs = go(["flat"], rots)
        best_rot = max(runs, key=_quick_key)["rot"]
        runs += go([n for n in names if n != "flat"], [best_rot])
    else:
        runs = go(names, rots)
        best_rot = max(runs, key=_quick_key)["rot"]

    if not hard and not any(r["ingredients"] for r in runs):
        variants.update(get_hard_variants(variants["flat"]))
        runs += go(_HARD, [best_rot])
    return runs


def _category_for(ingredients: set, ref_db, fallback: str) -> str:
    if not ingredients or ref_db is None or getattr(ref_db, "empty", True):
        return fallback if ingredients else "unknown"
    names = ref_db["ingredient"].astype(str).str.lower().str.strip()
    cats = (ref_db.loc[names.isin(ingredients), "category"]
            .astype(str).str.lower().str.strip())
    cats = [c for c in cats if c and c != "nan"]
    return Counter(cats).most_common(1)[0][0] if cats else fallback


def _select(runs: list[dict], ocfg: dict, ref_db) -> dict:
    n = len(runs)
    votes = Counter(i for r in runs for i in r["ingredients"])
    max_ing = max((len(r["ingredients"]) for r in runs), default=0)

    def score(r):
        ing = r["ingredients"]
        dict_term = len(ing) / max_ing if max_ing else 0.0
        agree_term = sum(votes[i] for i in ing) / (len(ing) * n) if ing else 0.0
        return 0.5 * dict_term + 0.3 * agree_term + 0.2 * r["conf"]

    best = max(runs, key=score)
    min_votes = ocfg.get("min_votes", 2)
    final = set(best["ingredients"]) | {i for i, v in votes.items() if v >= min_votes}
    same = [r for r in runs if r["rot"] == best["rot"]]
    support = {i: sum(i in r["ingredients"] for r in same) / len(same) for i in final}

    merged_scores: dict[str, float] = {}
    merged_margins: dict[str, float] = {}
    merged_evidence: dict[str, list[str]] = {}
    merged_partial: list[str] = []
    for r in same:
        for i, s in r.get("scores", {}).items():
            if s > merged_scores.get(i, 0.0):
                merged_scores[i] = s
                merged_evidence[i] = r["evidence"].get(i, [])
        for i, m in r.get("margins", {}).items():
            if m > merged_margins.get(i, 0.0):
                merged_margins[i] = m
        for h in r.get("partial_hint", []):
            if h not in merged_partial:
                merged_partial.append(h)

    return {
        "support": support,
        "ocr_conf": best["conf"],
        "ingredients": sorted(final),
        "category": _category_for(final, ref_db, best["category"]),
        "raw_text": best["text"],
        "backend": f"easyocr ({best['variant']}, rot {best['rot']}°, "
                   f"{len(runs)} runs)",
        "scores": {i: merged_scores[i] for i in final if i in merged_scores},
        "margins": {i: merged_margins[i] for i in final if i in merged_margins},
        "evidence": {i: merged_evidence[i] for i in final if i in merged_evidence},
        "partial_hint": merged_partial,
    }


def extract_text(img: Image.Image | list[Image.Image], cfg: dict, ref_db) -> dict:
    ocfg = (cfg or {}).get("ocr") or {}
    reader = get_easyocr_reader(ocfg.get("languages", ["en"]))

    frames = list(img) if isinstance(img, (list, tuple)) else [img]
    per_image: list[dict] = []
    all_ingredients: set[str] = set()
    merged_support: dict[str, float] = {}
    merged_scores: dict[str, float] = {}
    merged_margins: dict[str, float] = {}
    merged_evidence: dict[str, list[str]] = {}
    merged_partial: list[str] = []
    combined_raw: list[str] = []
    backend_bits: list[str] = []
    worst_glare = 0.0
    any_crop = False
    sharpness_acc = 0.0

    for frame in frames:
        rgb, info = prepare_foil(frame)
        print(f"  [prep] crop_found={info['crop_found']} glare={info['glare']*100:.1f}% "
              f"frame={info['frame_index']} size={rgb.shape[1]}x{rgb.shape[0]}")

        runs = _collect(reader, get_ocr_variants(rgb), ocfg, cfg, ref_db)
        out = _select(runs, ocfg, ref_db)
        per_image.append(out)
        all_ingredients.update(out["ingredients"])
        for i, s in out["support"].items():
            merged_support[i] = max(merged_support.get(i, 0.0), s)
        for i, s in out.get("scores", {}).items():
            merged_scores[i] = max(merged_scores.get(i, 0.0), s)
        for i, m in out.get("margins", {}).items():
            merged_margins[i] = max(merged_margins.get(i, 0.0), m)
        for i, ev in out.get("evidence", {}).items():
            if i not in merged_evidence or (ev and len(ev[0]) > len(merged_evidence[i][0] if merged_evidence[i] else "")):
                merged_evidence[i] = ev
        for h in out.get("partial_hint", []):
            if h not in merged_partial:
                merged_partial.append(h)
        combined_raw.append(out["raw_text"])
        backend_bits.append(out["backend"])
        worst_glare = max(worst_glare, info["glare"])
        any_crop = any_crop or info["crop_found"]
        sharpness_acc += info["sharpness"]

    n = max(1, len(frames))
    return {
        "ingredients": sorted(all_ingredients),
        "category": _category_for(all_ingredients, ref_db, "unknown"),
        "support": merged_support,
        "ocr_conf": (sum(r["ocr_conf"] for r in per_image) / n) if per_image else 0.0,
        "raw_text": " ".join(t for t in combined_raw if t),
        "backend": f"easyocr ({len(frames)} frame(s), merged)",
        "scores": merged_scores,
        "margins": merged_margins,
        "evidence": merged_evidence,
        "partial_hint": merged_partial,
        "per_image": per_image,
        "crop_found": any_crop,
        "glare": worst_glare,
        "sharpness": sharpness_acc / n,
    }


def extract_raw_text(img: Image.Image | list[Image.Image], cfg: dict,
                     engine: str = "auto") -> dict:
    ocfg = (cfg or {}).get("ocr") or {}
    reader = get_easyocr_reader(ocfg.get("languages", ["en"]))
    frames = list(img) if isinstance(img, (list, tuple)) else [img]
    joined_parts = []
    deskewed = None
    first_variants: dict = {}
    first_by_variant: dict = {}
    for frame_index, frame in enumerate(frames):
        rgb, info = prepare_foil(frame)
        variants = get_ocr_variants(rgb)
        variants.update(get_hard_variants(variants["flat"]))
        rots = list(ocfg.get("rotations", [0, 90, 180, 270]))
        min_conf = ocfg.get("min_conf", 0.10)
        flat_runs = {r: _read(reader, np.ascontiguousarray(np.rot90(variants["flat"], r // 90)),
                              min_conf) for r in rots}
        best_rot = max(flat_runs, key=lambda r: len(flat_runs[r][0]) * flat_runs[r][1])
        per_variant = {"flat": flat_runs[best_rot][0]}
        for name, v in variants.items():
            if name == "flat":
                continue
            rotated = np.ascontiguousarray(np.rot90(v, best_rot // 90))
            per_variant[name] = _read(reader, rotated, min_conf)[0]
        if frame_index == 0:
            deskewed, first_variants, first_by_variant = rgb, variants, per_variant
        joined_parts.append(" ".join(t for t in per_variant.values() if t))
    joined = " ".join(t for t in joined_parts if t)
    return {
        "easyocr": joined,
        "paddleocr": "",
        "text": joined,
        "backend": "easyocr",
        "ran": ["easyocr"],
        "best_rotation": 0,
        "per_variant": {},
        "deskewed": deskewed,
        "variants": first_variants,
        "easyocr_by_variant": first_by_variant,
    }
