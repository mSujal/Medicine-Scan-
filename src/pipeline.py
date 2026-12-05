from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import load_config
from src.decision import make_decision
from src.preprocess import autocrop_saliency
from src.text_branch.ocr import extract_text
from src.vision_branch.embedder import get_embedding


def load_resources() -> tuple:
    cfg = load_config()

    ref_path = Path("data/reference_db.csv")
    ref_db = pd.read_csv(ref_path) if ref_path.exists() else pd.DataFrame()

    brand_db_path = Path("data/brand_reference_db.csv")
    brand_db = pd.read_csv(brand_db_path) if brand_db_path.exists() else pd.DataFrame()

    comp_path = Path("data/composition_usage.csv")
    comp_db = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()

    emb_path = Path(cfg["paths"]["vision_embeddings"])
    if emb_path.exists():
        data = np.load(emb_path, allow_pickle=True)
        vis_embeddings = data["embeddings"]
        vis_strip_ids = data["strip_ids"]
    else:
        vis_embeddings, vis_strip_ids = None, None

    return cfg, ref_db, brand_db, vis_embeddings, vis_strip_ids, comp_db


def _run_vision_branch(
    front_img: Image.Image,
    brand_db: pd.DataFrame,
    vis_embeddings: np.ndarray,
    vis_strip_ids: np.ndarray,
    top_k: int = 5,
) -> dict:
    cropped = autocrop_saliency(front_img)
    query_emb = get_embedding(cropped)

    similarities = np.dot(vis_embeddings, query_emb)
    order = np.argsort(similarities)[::-1]

    ranked: list[tuple[str, float]] = []
    for idx in order[:top_k]:
        sim01 = float((similarities[idx] + 1) / 2)
        sid = str(vis_strip_ids[idx])
        row = brand_db[brand_db["brand"] == sid]
        bname = str(row.iloc[0]["brand"]) if not row.empty else sid
        ranked.append((bname, round(sim01, 3)))

    top_brand, top_sim = ranked[0] if ranked else (None, 0.0)
    return {
        "brand": top_brand,
        "confidence": top_sim,
        "top_k": ranked,
    }


def _run_text_branch(
    img_A: Image.Image | None,
    img_B: Image.Image | None,
    cfg: dict,
    ref_db: pd.DataFrame,
) -> tuple[dict, Image.Image | None, Image.Image | None]:
    empty = {
        "ingredients": [],
        "category": "unknown",
        "raw_text": "",
        "backend": "none",
        "skew_angle": 0.0,
    }

    if img_A is not None and img_B is not None:
        res_A = extract_text(img_A, cfg, ref_db)
        res_B = extract_text(img_B, cfg, ref_db)
        if len(res_A["ingredients"]) >= len(res_B["ingredients"]):
            return res_A, img_B, img_A
        return res_B, img_A, img_B

    if img_A is not None:
        return extract_text(img_A, cfg, ref_db), None, img_A

    if img_B is not None:
        return extract_text(img_B, cfg, ref_db), None, img_B

    return empty, None, None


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
    best_text, front_img, back_img = _run_text_branch(img_A, img_B, cfg, ref_db)

    text_result = {
        "ingredients": best_text.get("ingredients", []),
        "category": best_text.get("category", "unknown"),
        "raw_text": best_text.get("raw_text", ""),
        "backend": best_text.get("backend", "none"),
        "support": best_text.get("support", {}),
        "ocr_conf": best_text.get("ocr_conf"),
    }

    vision_result = None
    if front_img is not None and vis_embeddings is not None:
        try:
            vision_result = _run_vision_branch(
                front_img, brand_db, vis_embeddings, vis_strip_ids,
            )
        except Exception as e:
            print(f"[pipeline] vision branch failed: {e}")
            vision_result = None

    return make_decision(
        text_result=text_result,
        vision_result=vision_result,
        ref_db=ref_db,
        brand_db=brand_db,
        comp_db=comp_db if comp_db is not None else pd.DataFrame(),
        cfg=cfg,
    )


def predict_from_paths(
    path_a: str | Path,
    path_b: str | Path | None = None,
) -> dict:
    cfg, ref_db, brand_db, vis_embeddings, vis_strip_ids, comp_db = load_resources()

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
