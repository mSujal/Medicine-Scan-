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
    comp = extract_composition(text, ref_db, cfg) if text else \
        {"ingredients": [], "category": "unknown"}
    return {
        "variant": variant, "rot": rot, "text": text, "conf": conf,
        "ingredients": set(comp["ingredients"]), "category": comp["category"],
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
    return {
        "support": support,
        "ocr_conf": best["conf"],
        "ingredients": sorted(final),
        "category": _category_for(final, ref_db, best["category"]),
        "raw_text": best["text"],
        "backend": f"easyocr ({best['variant']}, rot {best['rot']}°, "
                   f"{len(runs)} runs)",
    }


def extract_text(img: Image.Image | list[Image.Image], cfg: dict, ref_db) -> dict:
    ocfg = cfg.get("ocr", {})
    reader = get_easyocr_reader(ocfg.get("languages", ["en"]))

    rgb, info = prepare_foil(img)
    print(f"  [prep] crop_found={info['crop_found']} glare={info['glare']*100:.1f}% "
          f"frame={info['frame_index']} size={rgb.shape[1]}x{rgb.shape[0]}")

    runs = _collect(reader, get_ocr_variants(rgb), ocfg, cfg, ref_db)
    out = _select(runs, ocfg, ref_db)
    out.update(crop_found=info["crop_found"], glare=info["glare"],
               sharpness=info["sharpness"])
    return out


def extract_raw_text(img: Image.Image | list[Image.Image], cfg: dict,
                     engine: str = "auto") -> dict:
    ocfg = cfg.get("ocr", {})
    reader = get_easyocr_reader(ocfg.get("languages", ["en"]))

    rgb, info = prepare_foil(img)
    variants = get_ocr_variants(rgb)
    variants.update(get_hard_variants(variants["flat"]))

    rots = list(ocfg.get("rotations", [0, 90, 180, 270]))
    min_conf = ocfg.get("min_conf", 0.10)
    flat_runs = {r: _read(reader, np.ascontiguousarray(np.rot90(variants["flat"], r // 90)),
                          min_conf) for r in rots}
    best_rot = max(flat_runs, key=lambda r: len(flat_runs[r][0]) * flat_runs[r][1])

    per_variant = {}
    for name, v in variants.items():
        if name == "flat":
            per_variant[name] = flat_runs[best_rot][0]
        else:
            rotated = np.ascontiguousarray(np.rot90(v, best_rot // 90))
            per_variant[name] = _read(reader, rotated, min_conf)[0]

    joined = " ".join(t for t in per_variant.values() if t)
    return {
        "easyocr": joined,
        "paddleocr": "",
        "text": joined,
        "backend": "easyocr",
        "ran": ["easyocr"],
        "best_rotation": best_rot,
        "deskewed": rgb,
        "variants": variants,
        "easyocr_by_variant": per_variant,
    }
