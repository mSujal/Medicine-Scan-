import sys
from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np
import pytesseract
import easyocr
import torch

from src.config import load_config
from src.preprocess import get_foil_variants
from src.text_branch.matcher import extract_composition

def main():
    if len(sys.argv) < 2:
        print("Usage: python -m tests.diagnose_ocr <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not Path(image_path).exists():
        print(f"Error: File not found at {image_path}")
        sys.exit(1)

    cfg = load_config()
    ref_db = pd.read_csv("data/reference_db.csv")
    img = Image.open(image_path).convert("RGB")

    print(f"Diagnosing image: {image_path}\n")

#     # 1. Test Tesseract
#     print("="*50)
#     print("TESSERACT RESULTS")
#     print("="*50)
#     variants = get_foil_variants(img)
#     psm = cfg["ocr"].get("psm", 11)
# 
#     for v_name in ["adaptive", "bilateral"]:
#         v_img = variants[v_name]
#         print(f"\n--- Variant: {v_name} ---")
#         for rot in range(4):
#             rotated = np.ascontiguousarray(np.rot90(v_img, rot))
#             text = pytesseract.image_to_string(rotated, config=f"--psm {psm}")
# 
#             # Only print if there's actual text
#             clean_text = " ".join(text.split())
#             if len(clean_text) > 5:
#                 result = extract_composition(text, ref_db, cfg)
#                 print(f"Rotation {rot*90}°:")
#                 print(f"  Raw Text: {clean_text[:150]}...")
#                 print(f"  Found: {result['ingredients']}")

    # 2. Test EasyOCR
    print("\n" + "="*50)
    print("EASYOCR RESULTS (Raw Image)")
    print("="*50)
    print("Initializing EasyOCR (this might take a second)...")
    reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())

    # Run EasyOCR on the raw image
    easy_res = reader.readtext(np.asarray(img), detail=0)
    easy_text = " ".join(easy_res)

    print("\nEasyOCR Raw Text:")
    print(easy_text)

    easy_result = extract_composition(easy_text, ref_db, cfg)
    print(f"\nEasyOCR Found: {easy_result['ingredients']}")
    print(f"Category: {easy_result['category']}")

if __name__ == "__main__":
    main()
