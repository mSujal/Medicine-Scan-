"""Back-face text branch B0 -> B1 -> B2 -> B3 as one pure function (image in, dict out)."""
import copy
import time

from src.core.B3_composition import extract_composition
from src.core.B2_names import name_candidates
from src.preprocess.B1_OCR import read_text
from src.preprocess.B0_upscale_sharpen import upscale


def with_upscale(cfg: dict, method: str, sharpen: bool) -> dict:
    """Copy of cfg with the B0 method / sharpening switched, for ablations."""
    c = copy.deepcopy(cfg)
    u = c.setdefault("upscale", {})
    u["method"] = method
    sh = u.setdefault("sharpen", {})
    sh.setdefault("amount", 0.6)
    sh.setdefault("sigma", 1.2)
    sh["enabled"] = bool(sharpen)
    return c


def run_back_text(img, cfg: dict, brand_names: dict, index: dict,
                  method: str | None = None, sharpen: bool | None = None) -> dict:
    """brand_names: {normalised brand: strip_id}; index: {canonical ingredient: aliases}.
    -> {'text', 'seconds', 'brand_candidates', 'ingredients'}"""
    if method is not None:
        cfg = with_upscale(cfg, method, bool(sharpen))
    gray = upscale(img, cfg)
    t0 = time.perf_counter()
    text = read_text(gray, cfg)
    seconds = time.perf_counter() - t0
    cands = name_candidates(text, list(brand_names), top_k=len(brand_names))
    for c in cands:
        c["strip_id"] = brand_names[c["name"]]
    return {"text": text, "seconds": round(seconds, 3), "brand_candidates": cands,
            "ingredients": extract_composition(text, index)}
