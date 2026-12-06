"""
Main Pipeline for MediScan.

Two branches:
  - Text branch   : OCR -> extract_composition -> canonical ingredients
  - Vision branch : Siamese embedding -> nearest brand in reference embeddings

Optional gatekeeper (config.yaml: gatekeeper.enabled): classifies each image as
front / back / not-a-medicine before anything else runs.

Decision layer (src/decision.py) fuses both, cross-validates against
brand_reference_db.csv, and abstains if the confidence is below
decision.abstain_threshold (config.yaml) or any hard blocker fires.

Heavy dependencies (torch, EasyOCR) are imported lazily, so importing this
module is cheap and works without them (useful for tests).

Reference and brand tables are loaded from the curated data/ingredients.csv
and data/brands.csv (richer schemas) and adapted to the column names the rest
of the code expects. See _adapt_ref_db and _adapt_brand_db.

B5: _run_vision_branch implements open-set rejection. The nearest brand is
only accepted if its raw cosine similarity clears vision.min_similarity AND
its margin over the runner-up clears vision.min_margin (both from config.yaml).
Otherwise brand is None and reject_reason names which threshold failed.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import cfg_get, load_config, require_file, resolve_path
from src.decision import make_decision
from src.category_map import canonical_category


# ===========================================================================
# Lazy wrappers around the heavy branches (tests replace these)
# ===========================================================================
def _extract_text(img: Image.Image, cfg: dict, ref_db: pd.DataFrame) -> dict:
    from src.text_branch.ocr import extract_text
    return extract_text(img, cfg, ref_db)


def _get_embedding(img: Image.Image, cfg: dict) -> np.ndarray:
    from src.vision_branch.embedder import autocrop_enabled, get_embedding
    return get_embedding(img, autocrop=autocrop_enabled(cfg))


def _gatekeeper_label(img: Image.Image) -> int:
    from src.vision_branch.gatekeeper_inference import classify_image_side
    return classify_image_side(img)


# ===========================================================================
# CSV adaptation
# ===========================================================================
def _adapt_ref_db(df: pd.DataFrame) -> pd.DataFrame:
    """ingredients.csv -> reference_db schema (ingredient, strength, category, aliases)."""
    if df is None or df.empty:
        return df
    if "canonical_name" not in df.columns:
        return df
    out = df.rename(columns={"canonical_name": "ingredient", "primary_usage": "category"})
    keep = [c for c in ("ingredient", "strength", "category", "aliases",
                        "usage", "supported") if c in out.columns]
    return out[keep]


def _adapt_brand_db(df: pd.DataFrame) -> pd.DataFrame:
    """brands.csv -> brand_reference_db schema, exploded per ingredient."""
    if df is None or df.empty:
        return df
    if "ingredient" in df.columns:
        return df
    if "ingredients" not in df.columns:
        return df

    rows: list[dict] = []
    for _, row in df.iterrows():
        ings = [s.strip() for s in str(row["ingredients"]).split("+") if s.strip()]
        strs = ([s.strip() for s in str(row.get("strengths", "")).split("+")]
                if pd.notna(row.get("strengths")) else [])
        raw_cat = row.get("usage_derived_primary") or row.get("usage_yours") or ""
        cat = canonical_category(raw_cat) if pd.notna(raw_cat) else "unknown"
        for i, ing in enumerate(ings):
            rows.append({
                "brand": str(row["brand"]),
                "ingredient": ing,
                "strength": strs[i] if i < len(strs) else "",
                "category": cat,
                "aliases": row.get("aliases") if pd.notna(row.get("aliases")) else "",
                "sources": row.get("source") if pd.notna(row.get("source")) else "",
            })
    return pd.DataFrame(rows)


# ===========================================================================
# Resource loading
# ===========================================================================
def _read_optional_csv(path: Path, what: str, consequence: str) -> pd.DataFrame:
    if path.is_file():
        return pd.read_csv(path)
    print(f"[pipeline] WARNING: {what} not found at {path}; {consequence}.")
    return pd.DataFrame()


def _load_vision_index(emb_path: Path) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load and validate results/vision_embeddings.npz."""
    if not emb_path.is_file():
        print(f"[pipeline] WARNING: vision index not found at {emb_path}; the vision branch is disabled. "
              "Build it with: python -m scripts.build_vision_index")
        return None, None

    data = np.load(emb_path, allow_pickle=False)
    try:
        vis_embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        vis_strip_ids = np.asarray(data["strip_ids"])
    except KeyError as e:
        raise ValueError(
            f"Corrupt vision index {emb_path}: missing key {e.args[0]!r}. "
            "Rebuild it with scripts/build_vision_index.py") from e

    if vis_embeddings.ndim != 2 or len(vis_embeddings) != len(vis_strip_ids):
        raise ValueError(
            f"Corrupt vision index {emb_path}: embeddings {vis_embeddings.shape} "
            f"vs strip_ids {vis_strip_ids.shape}. Rebuild it with scripts/build_vision_index.py")
    return vis_embeddings, vis_strip_ids


def load_resources(cfg: dict | None = None) -> tuple:
    """Load config, reference databases, and vision embeddings."""
    cfg = cfg if cfg is not None else load_config()

    ref_path = require_file(resolve_path(cfg, "reference_db"), "Ingredient reference DB",
                            "The text branch cannot match any ingredient without it.")
    ref_db = _adapt_ref_db(pd.read_csv(ref_path))

    brand_db = _adapt_brand_db(
        _read_optional_csv(resolve_path(cfg, "brand_db"), "Brand reference DB",
                           "brand names will not be recognised"))
    comp_db = _read_optional_csv(resolve_path(cfg, "composition_usage"), "Composition->usage table",
                                 "the use case falls back to ingredient categories")

    vis_embeddings, vis_strip_ids = _load_vision_index(resolve_path(cfg, "vision_embeddings"))

    return cfg, ref_db, brand_db, vis_embeddings, vis_strip_ids, comp_db


_RESOURCES: tuple | None = None


def get_resources(reload: bool = False) -> tuple:
    """Load resources once per process."""
    global _RESOURCES
    if _RESOURCES is None or reload:
        _RESOURCES = load_resources()
    return _RESOURCES


# ===========================================================================
# Vision branch
# ===========================================================================
def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _brand_names(brand_db: pd.DataFrame) -> dict[str, str]:
    """slug(brand or alias) -> brand name."""
    names: dict[str, str] = {}
    if brand_db is None or brand_db.empty or "brand" not in brand_db.columns:
        return names
    for _, row in brand_db.iterrows():
        brand = str(row["brand"])
        names.setdefault(_slug(brand), brand)
        if pd.notna(row.get("aliases")):
            for a in str(row["aliases"]).split("|"):
                if a.strip():
                    names.setdefault(_slug(a), brand)
    return names


def _run_vision_branch(
    front_img: Image.Image,
    brand_db: pd.DataFrame,
    vis_embeddings: np.ndarray,
    vis_strip_ids: np.ndarray,
    cfg: dict | None = None,
    top_k: int | None = None,
) -> dict:
    """Embed the image, rank distinct brands, apply open-set rejection."""
    top_k = top_k or cfg_get(cfg, "vision", "top_k", 5)
    query_emb = _get_embedding(front_img, cfg or {})

    similarities = vis_embeddings @ query_emb
    best: dict[str, float] = {}
    for idx in np.argsort(-similarities):
        sid = str(vis_strip_ids[idx])
        if sid not in best:
            best[sid] = float(similarities[idx])
            if len(best) >= top_k:
                break

    names = _brand_names(brand_db)
    ranked = [(names.get(_slug(sid), sid), round((sim + 1) / 2, 3)) for sid, sim in best.items()]
    raw = list(best.values())
    if not ranked:
        return {"brand": None, "confidence": 0.0, "top_k": [],
                "similarity": None, "margin": None,
                "accepted": False, "reject_reason": "no candidates"}

    top_sim = raw[0]
    runner_up = raw[1] if len(raw) > 1 else 0.0
    margin = top_sim - runner_up

    # B5: open-set rejection.
    min_similarity = float(cfg_get(cfg, "vision", "min_similarity", 0.50))
    min_margin = float(cfg_get(cfg, "vision", "min_margin", 0.05))
    accepted = top_sim >= min_similarity and margin >= min_margin

    if top_sim < min_similarity:
        reject_reason = f"similarity {top_sim:.3f} < {min_similarity}"
    elif margin < min_margin:
        reject_reason = f"margin {margin:.3f} < {min_margin}"
    else:
        reject_reason = None

    return {
        "brand": ranked[0][0] if accepted else None,
        "confidence": ranked[0][1] if accepted else 0.0,
        "top_k": ranked,
        "similarity": round(top_sim, 4),
        "margin": round(margin, 4),
        "accepted": accepted,
        "reject_reason": reject_reason,
    }


# ===========================================================================
# Text branch
# ===========================================================================
def _pick_back(results: dict[str, dict], sides: dict[str, int] | None) -> str:
    """Return "A" or "B": the image that carries the ingredient list."""
    if sides:
        a, b = sides.get("A"), sides.get("B")
        if a == 1 and b != 1:
            return "A"
        if b == 1 and a != 1:
            return "B"

    def key(k: str) -> tuple:
        r = results[k]
        return (len(r.get("ingredients", [])), len(r.get("raw_text", "") or ""))

    return "B" if key("B") > key("A") else "A"


def _run_text_branch(
    img_A: Image.Image | None,
    img_B: Image.Image | None,
    cfg: dict,
    ref_db: pd.DataFrame,
    sides: dict[str, int] | None = None,
) -> tuple[dict, Image.Image | None, Image.Image | None]:
    """Run OCR on whichever images are provided and return (best_text_result, front, back)."""
    empty = {"ingredients": [], "category": "unknown", "raw_text": "", "brand_text": "",
             "backend": "none", "skew_angle": 0.0}

    imgs = {"A": img_A, "B": img_B}
    results = {k: _extract_text(im, cfg, ref_db) for k, im in imgs.items() if im is not None}
    if not results:
        return empty, None, None

    brand_text = " ".join((r.get("raw_text") or "") for r in results.values()).strip()

    if len(results) == 2:
        back_key = _pick_back(results, sides)
        front_key = "B" if back_key == "A" else "A"
        best = dict(results[back_key])
        best["brand_text"] = brand_text
        return best, imgs[front_key], imgs[back_key]

    only = next(iter(results))
    best = dict(results[only])
    best["brand_text"] = brand_text
    if sides and sides.get(only) == 0:
        return best, imgs[only], None
    return best, None, imgs[only]


# ===========================================================================
# Main predict
# ===========================================================================
def predict(
    img_A: Image.Image | None,
    img_B: Image.Image | None,
    cfg: dict,
    ref_db: pd.DataFrame,
    brand_db: pd.DataFrame,
    vis_embeddings: np.ndarray | None,
    vis_strip_ids: np.ndarray | None,
    comp_db: pd.DataFrame | None = None,
) -> dict:
    """End-to-end prediction."""
    comp = comp_db if comp_db is not None else pd.DataFrame()

    sides: dict[str, int] | None = None
    if cfg_get(cfg, "gatekeeper", "enabled", False):
        sides = {k: _gatekeeper_label(im) for k, im in (("A", img_A), ("B", img_B)) if im is not None}
        if any(v == 2 for v in sides.values()):
            result = make_decision(None, None, ref_db, brand_db, comp, cfg)
            result["abstain_reason"] = "gatekeeper: the image does not look like a medicine pack"
            result["warnings"] = list(result.get("warnings", [])) + [result["abstain_reason"]]
            return result

    best_text, front_img, back_img = _run_text_branch(img_A, img_B, cfg, ref_db, sides)

    text_result = {
        "ingredients": best_text.get("ingredients", []),
        "category": best_text.get("category", "unknown"),
        "raw_text": best_text.get("raw_text", ""),
        "brand_text": best_text.get("brand_text", ""),
        "backend": best_text.get("backend", "none"),
        "support": best_text.get("support", {}),
        "ocr_conf": best_text.get("ocr_conf"),
        "margins": best_text.get("margins", {}),
        "evidence": best_text.get("evidence", {}),
        "partial_hint": best_text.get("partial_hint", []),
    }

    vision_result = None
    # BUGFIX: If only the back is provided, run vision on the back anyway.
    vision_img = front_img if front_img is not None else back_img
    if vision_img is not None and vis_embeddings is not None:
        try:
            vision_result = _run_vision_branch(
                vision_img, brand_db, vis_embeddings, vis_strip_ids, cfg,
            )
        except (FileNotFoundError, RuntimeError):
            raise
        except Exception as e:
            print(f"[pipeline] vision branch failed: {e}")
            vision_result = None

    return make_decision(
        text_result=text_result,
        vision_result=vision_result,
        ref_db=ref_db,
        brand_db=brand_db,
        comp_db=comp,
        cfg=cfg,
    )


# ===========================================================================
# Convenience entrypoint
# ===========================================================================
def predict_from_paths(
    path_a: str | Path,
    path_b: str | Path | None = None,
) -> dict:
    """Thin wrapper: load images from disk, load resources (once), run predict."""
    cfg, ref_db, brand_db, vis_embeddings, vis_strip_ids, comp_db = get_resources()

    img_a = Image.open(path_a).convert("RGB") if path_a else None
    img_b = Image.open(path_b).convert("RGB") if path_b else None

    return predict(
        img_A=img_a,
        img_B=img_b,
        cfg=cfg,
        ref_db=ref_db,
        brand_db=brand_db,
        vis_embeddings=vis_embeddings,
        vis_strip_ids=vis_strip_ids,
        comp_db=comp_db,
    )
