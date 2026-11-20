"""Back-face text branch, multi-rotation version. Pure: image in, dict out."""
from src.core.B3_composition import extract_composition
from src.preprocess.ocr_multi import read_back


def run_back_text_multi(img, cfg, brand_names, index, min_score=0.75):
    r = read_back(img, cfg, list(brand_names))
    cands = [{"name": n, "score": round(s, 3), "strip_id": brand_names[n]}
             for n, s in sorted(r["scores"].items(), key=lambda x: -x[1]) if s >= min_score]
    return {"text": r["text"], "seconds": r["seconds"], "rotations_used": r["rotations_used"],
            "scores": r["scores"], "brand_candidates": cands,
            "ingredients": extract_composition(r["text"], index)}
