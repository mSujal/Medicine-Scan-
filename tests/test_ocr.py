import argparse
import os
from pathlib import Path

import easyocr
import torch
from paddleocr import PaddleOCR

from src.config import load_config

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

_easy_reader = None
_paddle_reader = None


def get_easy_ocr_reader(languages):
    global _easy_reader
    if _easy_reader is None:
        print("Initializing EasyOCR")
        _easy_reader = easyocr.Reader(languages, gpu=torch.cuda.is_available())
    return _easy_reader


def run_easy_ocr(reader, image_path):
    try:
        return " ".join(reader.readtext(str(image_path), detail=0))
    except Exception as e:
        print(f"EASYOCR failed: {e}")
        return ""


def get_paddle_ocr_reader(languages):
    global _paddle_reader
    if _paddle_reader is None:
        print("Initializing PaddleOCR")
        # Map language list (e.g., ['ne', 'en'] -> 'ne', ['en'] -> 'en')
        lang = "ne" if "ne" in languages else (languages[0] if languages else "en")
        _paddle_reader = PaddleOCR(
            lang=lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
        )
    return _paddle_reader


def run_paddle_ocr(reader, image_path):
    try:
        results = reader.predict(str(image_path))
        texts = []
        for res in results:
            texts.extend(res.get("rec_texts", []))
        return " ".join(texts)
    except Exception as e:
        print(f"PADDLEOCR failed: {e}")
        return ""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to input image")
    ap.add_argument("--config", default="config.yaml", help="Path to config file")
    ap.add_argument(
        "--engine",
        choices=["easy", "paddle", "both"],
        default="both",
        help="OCR engine to run",
    )
    args = ap.parse_args()

    img_path = Path(args.image).expanduser().resolve()
    if not img_path.is_file():
        raise FileNotFoundError(f"Image not found: {img_path}")

    cfg = load_config(args.config)
    langs = cfg.get("ocr", {}).get("languages", ["en"])
    if isinstance(langs, str):
        langs = [langs]

    if args.engine in ("easy", "both"):
        easy = get_easy_ocr_reader(langs)
        easy_text = run_easy_ocr(easy, img_path)
        print(f"\n--- EasyOCR ({langs}) ---\n{easy_text}")

    if args.engine in ("paddle", "both"):
        paddle = get_paddle_ocr_reader(langs)
        paddle_text = run_paddle_ocr(paddle, img_path)
        print(f"\n--- PaddleOCR ({langs}) ---\n{paddle_text}")
