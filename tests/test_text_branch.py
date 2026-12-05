"""
Batch OCR test: EasyOCR vs PaddleOCR over a LIST of back-of-pack images.

Engines are initialised ONCE, then every image in the list is run through
crop -> deskew -> de-glare -> EasyOCR -> PaddleOCR (optionally Paddle on foil
variants). Everything is written to results/ocr_test_log_<timestamp>.txt
(plus a .json with the raw texts).

Image list file: one path per line; blank lines and lines starting with # are
ignored. Relative paths are tried as-is, then relative to the list file.

Usage:
    python -m tests.test_text_branch --list images.txt
    python -m tests.test_text_branch --list images.txt --variants --save-intermediates
    python -m tests.test_text_branch --list images.txt --paddle-lang devanagari
    python -m tests.test_text_branch --image a.jpg --image b.jpg
"""

import argparse
import json
import os
import sys
import time
import traceback

# Paddle 3.x on CPU can crash inside its oneDNN (MKLDNN) kernels with
# "ConvertPirAttribute2RuntimeAttribute not support ...". Must be set before
# paddle is imported.
os.environ.setdefault("FLAGS_use_mkldnn", "0")
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.preprocess import autocrop_saliency, get_foil_variants


# ===========================================================================
# Engine singletons
# ===========================================================================
_easy_reader = None
_paddle_reader = None
_paddle_major = None  # 2 or 3, detected from the installed package

# Longest image side PaddleOCR's detector will see. The library default
# (960 on 2.x) shrinks phone photos so much that small ingredient text is lost.
PADDLE_DET_MAX_SIDE = 1920


def get_easyocr_reader(languages):
    global _easy_reader
    if _easy_reader is None:
        print("Initializing EasyOCR...")
        import easyocr
        try:
            import torch
            gpu = torch.cuda.is_available()
        except Exception:
            gpu = False
        _easy_reader = easyocr.Reader(languages, gpu=gpu)
    return _easy_reader


def _detect_paddle_major() -> int:
    """Pick the API generation from the installed version, not by trial and error.
    (PaddleOCR 2.x silently ignores unknown kwargs, so try/except on the
    constructor can quietly leave features switched off.)"""
    try:
        import paddleocr
        return int(str(paddleocr.__version__).split(".")[0])
    except Exception:
        return 3


def get_paddleocr_reader(lang: str = "en"):
    """
    lang: PaddleOCR language code, e.g. "en", "devanagari", "latin", "ch".
    This is NOT the EasyOCR language list: PaddleOCR loads one language model.
    """
    global _paddle_reader, _paddle_major
    if _paddle_reader is None:
        from paddleocr import PaddleOCR
        _paddle_major = _detect_paddle_major()
        print(f"Initializing PaddleOCR (major={_paddle_major}, lang={lang})...")

        if _paddle_major >= 3:
            _paddle_reader = PaddleOCR(
                lang=lang,
                # We already deskew + de-glare; these extra doc models are slow
                # and can re-warp the image.
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True,       # per-line 0/180 flips
                text_det_limit_type="max",
                text_det_limit_side_len=PADDLE_DET_MAX_SIDE,
                enable_mkldnn=False,                 # avoids the oneDNN crash on CPU
            )
        else:
            _paddle_reader = PaddleOCR(
                lang=lang,
                use_angle_cls=True,
                det_limit_side_len=PADDLE_DET_MAX_SIDE,
                show_log=False,
            )
    return _paddle_reader


# ===========================================================================
# Skew estimation (with confidence gating)
# ===========================================================================
def _estimate_skew_hough(gray: np.ndarray, max_angle: float = 30.0) -> tuple:
    """
    Returns (angle, n_inlier_lines). angle=0 with n<3 means "no confident estimate".
    """
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=80,
        minLineLength=max(50, gray.shape[1] // 15),
        maxLineGap=10,
    )
    if lines is None:
        return 0.0, 0

    lines = np.asarray(lines)
    if lines.ndim == 3:
        lines = lines[:, 0, :]
    elif lines.ndim == 1:
        lines = lines.reshape(-1, 4)

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line
        dx, dy = int(x2 - x1), int(y2 - y1)
        if dx == 0:
            continue
        ang = np.degrees(np.arctan2(dy, dx))
        if ang > 90:
            ang -= 180
        elif ang < -90:
            ang += 180
        if abs(ang) <= max_angle:
            angles.append(ang)

    if len(angles) < 3:
        return 0.0, len(angles)

    # Require agreement: median absolute deviation < 3°
    arr = np.array(angles)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad > 3.0:
        return 0.0, len(angles)

    return med, len(angles)


def _estimate_skew_projection(gray: np.ndarray,
                              angle_range: tuple = (-30, 30),
                              step: float = 1.0) -> float:
    h, w = gray.shape
    if h < 10 or w < 10:
        return 0.0

    scale = 800 / max(h, w)
    small = gray if scale >= 1 else cv2.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    _, bw = cv2.threshold(small, 0, 255,
                          cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((1, 15), np.uint8))

    best_angle, best_score, scores = 0.0, -1.0, []
    for ang in np.arange(angle_range[0], angle_range[1] + step, step):
        M = cv2.getRotationMatrix2D((bw.shape[1] / 2, bw.shape[0] / 2), ang, 1.0)
        rotated = cv2.warpAffine(bw, M, (bw.shape[1], bw.shape[0]),
                                 flags=cv2.INTER_NEAREST, borderValue=0)
        score = float(np.var(rotated.sum(axis=1)))
        scores.append(score)
        if score > best_score:
            best_score, best_angle = score, ang

    # Confidence: best score must be meaningfully above the median
    if not scores:
        return 0.0
    median_score = float(np.median(scores))
    if median_score <= 0 or best_score / median_score < 1.1:
        return 0.0

    return float(best_angle)


def estimate_skew(img: Image.Image) -> float:
    """
    Returns a *trusted* skew angle. 0.0 when the estimate is low-confidence.
    A bad deskew is worse than no deskew, so we bail out aggressively.
    """
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)

    try:
        a_hough, n_lines = _estimate_skew_hough(gray)
    except Exception as e:
        print(f"  [estimate_skew] hough failed: {e}")
        a_hough, n_lines = 0.0, 0

    try:
        a_proj = _estimate_skew_projection(gray)
    except Exception as e:
        print(f"  [estimate_skew] projection failed: {e}")
        a_proj = 0.0

    print(f"  hough={a_hough:+.2f}° (n_lines={n_lines})  "
          f"projection={a_proj:+.2f}°")

    # Confidence gates
    if n_lines < 3:
        print("  -> REJECT: too few Hough inliers (<3)")
        return 0.0
    if abs(a_hough) > 20.0:
        print(f"  -> REJECT: |hough|={abs(a_hough):.1f}° > 20° "
              f"(likely locking onto a non-text edge)")
        return 0.0
    if a_hough != 0 and a_proj != 0 and abs(a_hough - a_proj) > 5.0:
        print(f"  -> REJECT: hough/projection disagree by "
              f"{abs(a_hough - a_proj):.1f}° > 5°")
        return 0.0

    # Prefer Hough when both available; else whichever is non-zero
    if a_hough != 0:
        return a_hough
    if a_proj != 0:
        return a_proj
    return 0.0


def deskew_image(img: Image.Image, angle: float) -> Image.Image:
    if abs(angle) < 0.5:
        return img
    arr = np.array(img)
    h, w = arr.shape[:2]
    center = (w / 2, h / 2)

    rad = np.deg2rad(abs(angle))
    new_w = int(w * np.cos(rad) + h * np.sin(rad))
    new_h = int(h * np.cos(rad) + w * np.sin(rad))

    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    M[0, 2] += new_w / 2 - center[0]
    M[1, 2] += new_h / 2 - center[1]

    rotated = cv2.warpAffine(arr, M, (new_w, new_h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(rotated)


# ===========================================================================
# De-glare (conservative: skip if glare covers too much area)
# ===========================================================================
def remove_glare(img: Image.Image, max_glare_frac: float = 0.15) -> np.ndarray:
    """
    Inpaint blown-out white regions. Skips inpaint if glare covers more than
    max_glare_frac of the image (inpainting that much destroys the content).
    """
    rgb = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    _, glare_mask = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    glare_mask = cv2.dilate(glare_mask, kernel, iterations=2)

    frac = glare_mask.sum() / 255 / glare_mask.size
    print(f"  glare fraction = {frac * 100:.2f}%")
    if frac > max_glare_frac:
        print(f"  -> SKIP inpaint (glare > {max_glare_frac * 100:.0f}%)")
        return rgb

    return cv2.inpaint(rgb, glare_mask, inpaintRadius=3,
                       flags=cv2.INPAINT_TELEA)


# ===========================================================================
# Engine runners
# ===========================================================================
def run_easyocr(reader, image_np: np.ndarray) -> str:
    try:
        return " ".join(reader.readtext(image_np, detail=0))
    except Exception as e:
        print(f"  [easyocr] failed: {e}")
        return ""


def _to_bgr(image_np: np.ndarray) -> np.ndarray:
    """PaddleOCR follows OpenCV conventions (BGR). Our pipeline is RGB."""
    if image_np.ndim == 2:
        return cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
    if image_np.shape[2] == 4:
        return cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)


def _parse_paddle_v3(results) -> tuple:
    """3.x: predict() yields result objects (dict-like) with rec_texts/rec_scores."""
    texts, scores = [], []
    for res in results or []:
        data = res
        if not (hasattr(res, "get") and "rec_texts" in res):
            j = getattr(res, "json", None)          # fallback: res.json["res"]
            data = (j.get("res", j) if isinstance(j, dict) else {}) or {}
        texts.extend(str(t) for t in data.get("rec_texts", []))
        scores.extend(float(s) for s in data.get("rec_scores", []))
    return texts, scores


def _parse_paddle_v2(result) -> tuple:
    """2.x: [[ [box, (text, conf)], ... ]]"""
    texts, scores = [], []
    if not result or not result[0]:
        return texts, scores
    for item in result[0]:
        if len(item) >= 2 and isinstance(item[1], (list, tuple)) and item[1]:
            texts.append(str(item[1][0]))
            if len(item[1]) > 1:
                scores.append(float(item[1][1]))
    return texts, scores


def run_paddleocr(reader, image_np: np.ndarray) -> str:
    """Runs PaddleOCR once; picks the 2.x or 3.x call based on installed version."""
    try:
        bgr = _to_bgr(image_np)
        if (_paddle_major or _detect_paddle_major()) >= 3:
            texts, scores = _parse_paddle_v3(reader.predict(bgr))
        else:
            texts, scores = _parse_paddle_v2(reader.ocr(bgr, cls=True))

        mean_conf = float(np.mean(scores)) if scores else 0.0
        print(f"  [paddleocr] lines={len(texts)}  mean_conf={mean_conf:.3f}")
        return " ".join(texts)
    except Exception:
        # Show the real error instead of swallowing it
        print("  [paddleocr] FAILED:")
        traceback.print_exc(file=sys.stdout)
        return ""


# ===========================================================================
# Helpers
# ===========================================================================
def banner(s):
    print(f"\n{'=' * 12} {s} {'=' * 12}")


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _save_pil(img: Image.Image, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    print(f"  saved: {_rel(path)}")


def _save_np(arr: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr)
    print(f"  saved: {_rel(path)}")


def _save_text(text: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"  saved: {_rel(path)}")


class Tee:
    """Mirror stdout into the log file."""
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()

    def close(self):
        self.f.close()


def read_image_list(list_path: Path) -> list:
    base = list_path.resolve().parent
    paths = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        line = line.strip().strip('"').strip("'")
        if not line or line.startswith("#"):
            continue
        p = Path(line).expanduser()
        if not p.is_absolute() and not p.exists():
            p = base / p
        paths.append(p)
    return paths


# ===========================================================================
# One image
# ===========================================================================
def process_image(path: Path, easy, paddle, debug_root: Path,
                  use_variants: bool, save_inter: bool) -> dict:
    row = {"image": str(path), "ok": False}
    out_dir = debug_root / path.stem

    img = Image.open(path).convert("RGB")
    t = time.time()
    cropped = autocrop_saliency(img)
    print(f"[load+crop] input={img.size} cropped={cropped.size} "
          f"({time.time() - t:.2f}s)")

    angle = estimate_skew(cropped)
    deskewed = deskew_image(cropped, angle)
    print(f"[deskew] angle={angle:+.2f}°  size={deskewed.size}")

    deglared = remove_glare(deskewed)

    if save_inter:
        _save_pil(deskewed, out_dir / "02_deskewed.jpg")
        _save_np(cv2.cvtColor(deglared, cv2.COLOR_RGB2BGR),
                 out_dir / "03_deglared.png")

    # --- EasyOCR ---
    t = time.time()
    easy_text = run_easyocr(easy, deglared).strip()
    easy_t = time.time() - t
    print(f"\n-- EASYOCR  ({easy_t:.2f}s, {len(easy_text)} chars) --\n{easy_text}")

    # --- PaddleOCR ---
    t = time.time()
    paddle_text = run_paddleocr(paddle, deglared).strip()
    paddle_t = time.time() - t
    print(f"\n-- PADDLEOCR  ({paddle_t:.2f}s, {len(paddle_text)} chars) --\n{paddle_text}")

    if save_inter:
        _save_text(easy_text, out_dir / "05_easyocr.txt")
        _save_text(paddle_text, out_dir / "06_paddleocr.txt")

    # --- PaddleOCR on foil variants (slow, optional) ---
    variant_texts = {}
    if use_variants:
        for v_name, v_img in get_foil_variants(deskewed).items():
            t = time.time()
            text = run_paddleocr(paddle, v_img).strip()
            variant_texts[v_name] = text
            print(f"\n-- PADDLE [{v_name}]  ({time.time() - t:.2f}s, "
                  f"{len(text)} chars) --\n{text}")
            if save_inter:
                _save_text(text, out_dir / f"07_paddle_{v_name}.txt")

    row.update({
        "ok": True,
        "skew_angle": angle,
        "easyocr_text": easy_text,
        "easyocr_sec": round(easy_t, 2),
        "paddleocr_text": paddle_text,
        "paddleocr_sec": round(paddle_t, 2),
        "paddle_variants": variant_texts,
    })
    return row


# ===========================================================================
# Main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", help="text file with one image path per line")
    ap.add_argument("--image", action="append", default=[],
                    help="single image path (repeatable); combined with --list")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--paddle-lang", default="en",
                    help="PaddleOCR language model, e.g. en, devanagari, latin")
    ap.add_argument("--variants", action="store_true",
                    help="also run PaddleOCR on the foil variants (slow)")
    ap.add_argument("--save-intermediates", action="store_true",
                    help="per-image deskewed/de-glared images and text files")
    args = ap.parse_args()

    # ---- collect images ----
    paths = []
    if args.list:
        paths += read_image_list(Path(args.list))
    paths += [Path(p).expanduser() for p in args.image]
    if not paths:
        ap.error("give --list <file> and/or --image <path>")

    cfg = load_config(args.config)
    results_root = resolve_path(cfg, "results")
    results_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = results_root / f"ocr_test_log_{stamp}.txt"
    json_path = results_root / f"ocr_test_results_{stamp}.json"
    debug_root = results_root / "debug" / "text_branch"

    tee = Tee(log_path)
    sys.stdout = tee

    rows = []
    try:
        banner("RUN INFO")
        print(f"started        : {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"images         : {len(paths)}")
        print(f"paddle lang    : {args.paddle_lang}")
        print(f"paddle variants: {args.variants}")
        print(f"log file       : {_rel(log_path)}")

        # ---- init engines ONCE ----
        banner("INIT ENGINES (once)")
        langs = cfg["ocr"].get("languages", ["en"])
        t = time.time()
        easy = get_easyocr_reader(langs)
        print(f"EasyOCR ready in {time.time() - t:.1f}s")
        t = time.time()
        paddle = get_paddleocr_reader(args.paddle_lang)
        print(f"PaddleOCR ready in {time.time() - t:.1f}s")

        # ---- run all images ----
        for i, path in enumerate(paths, 1):
            banner(f"IMAGE {i}/{len(paths)}: {path.name}")
            print(f"path: {path}")
            if not path.exists():
                print("  !! file not found, skipping")
                rows.append({"image": str(path), "ok": False,
                             "error": "file not found"})
                continue
            try:
                rows.append(process_image(path, easy, paddle, debug_root,
                                          args.variants, args.save_intermediates))
            except Exception:
                print("  !! failed on this image:")
                traceback.print_exc(file=sys.stdout)
                rows.append({"image": str(path), "ok": False,
                             "error": "exception, see log"})

        # ---- summary ----
        banner("SUMMARY")
        print(f"{'image':32s} {'skew':>7s} {'easy ch':>8s} {'easy s':>7s} "
              f"{'padl ch':>8s} {'padl s':>7s}")
        for r in rows:
            name = Path(r["image"]).name[:32]
            if not r["ok"]:
                print(f"{name:32s}  FAILED ({r.get('error', '?')})")
                continue
            print(f"{name:32s} {r['skew_angle']:+6.2f}° "
                  f"{len(r['easyocr_text']):8d} {r['easyocr_sec']:7.1f} "
                  f"{len(r['paddleocr_text']):8d} {r['paddleocr_sec']:7.1f}")

        json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        print(f"\nlog  : {_rel(log_path)}")
        print(f"json : {_rel(json_path)}")

    finally:
        sys.stdout = tee.stdout
        tee.close()
        print(f"\nSaved log -> {log_path}")


if __name__ == "__main__":
    main()
