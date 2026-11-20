"""Why did r016 @25% legibility (seed 1) become pantop? Prints B2 matched strings. DEV."""
import copy
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps
from src.B0_upscale_sharpen import upscale
from src.B2_names import load_brand_names, name_candidates
from src.B3_composition import build_ingredient_index
from src.degrade import degrade, detect_boxes
from src.text_final import run_text_final

cfg = yaml.safe_load(open("config.yaml"))
c = copy.deepcopy(cfg); c.setdefault("upscale", {}).setdefault("sharpen", {})["enabled"] = False
bn = load_brand_names("data/products.csv"); idx = build_ingredient_index("data/products.csv")
lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
p = lab[(lab.strip_id == "r016") & (lab.side == "back")].iloc[0].image_path
base = upscale(np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("L")), c)
boxes = detect_boxes(base)
out = run_text_final(degrade(base, boxes, 25, seed=1001), cfg, bn, idx)
print("boxes:", len(boxes))
for r in name_candidates(out["text"], list(bn), top_k=5, min_score=0.6):
    print(r)
