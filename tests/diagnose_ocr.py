import sys
from pathlib import Path

import easyocr
import numpy as np
import pandas as pd
from PIL import Image

from src.config import load_config, resolve_path
from src.pipeline import _adapt_ref_db
from src.text_branch.matcher import extract_composition
from src.vision_branch.loading import device


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m tests.diagnose_ocr <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not Path(image_path).exists():
        print(f"Error: File not found at {image_path}")
        sys.exit(1)

    cfg = load_config()
    ref_path = resolve_path(cfg, "reference_db")
    ref_db = _adapt_ref_db(pd.read_csv(ref_path))
    img = Image.open(image_path).convert("RGB")

    print(f"Diagnosing image: {image_path}\n")

    print("\n" + "="*50)
    print("EASYOCR RESULTS (Raw Image)")
    print("="*50)
    print("Initializing EasyOCR (this might take a second)...")
    reader = easyocr.Reader(['en'], gpu=device.type == "cuda")

    easy_res = reader.readtext(np.asarray(img), detail=0)
    easy_text = " ".join(easy_res)

    print("\nEasyOCR Raw Text:")
    print(easy_text)

    easy_result = extract_composition(easy_text, ref_db, cfg)
    print(f"\nEasyOCR Found: {easy_result['ingredients']}")
    print(f"Category: {easy_result['category']}")


if __name__ == "__main__":
    main()
