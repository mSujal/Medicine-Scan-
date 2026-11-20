"""Does the prefix guard change any decision on your real back photos? Runs the frozen text
branch once per back image (flags forced off), then applies the guard to the same scores
(identical to the in-pipeline flag, which also applies it after the rotation merge).
Run from the repo root (about 5-15 s per image):
    python -m scripts.prefix_guard_check
Writes results/prefix_guard_check.csv."""
import copy
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image, ImageOps

from src.core.B2_names import load_brand_names
from src.core.B3_composition import build_ingredient_index
from src.core.decision import decide
from src.experimental.prefix_guard import apply_prefix_guard, ingredient_aliases
from src.text.text_final import run_text_final


def _top(scores, names, cfg):
    ranked = sorted(((names[n], s, None) for n, s in scores.items()), key=lambda x: -x[1])[:5]
    d = decide(ranked, cfg)
    return (ranked[0][0] if ranked else None), (ranked[0][1] if ranked else 0.0), d["status"]


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    cfg0 = copy.deepcopy(cfg)
    cfg0.setdefault("text", {})["experimental"] = {}
    prod_csv = "data/products.csv"
    names, index = load_brand_names(prod_csv), build_ingredient_index(prod_csv)
    aliases = ingredient_aliases(index)
    cap = ((cfg.get("text") or {}).get("experimental") or {}).get("prefix_guard_cap", 0.85)
    lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
    back = lab[(lab["side"] == "back") | ((lab["side"] == "bottle") & lab["id"].str.endswith("-back"))]
    rows = []
    for _, r in back.iterrows():
        p = Path(r["image_path"])
        if not p.exists():
            print(f"missing file: {p.name}")
            continue
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        out = run_text_final(img, cfg0, names, index)
        g, flagged = apply_prefix_guard(out["text"], out["scores"], aliases, cap=cap)
        sid0, s0, st0 = _top(out["scores"], names, cfg)
        sid1, s1, st1 = _top(g, names, cfg)
        truth = r["strip_id"].strip()
        rows.append({"id": r["id"], "truth": truth, "before": f"{sid0} {s0:.2f} {st0}",
                     "after": f"{sid1} {s1:.2f} {st1}", "flagged": ",".join(flagged),
                     "conf_correct_before": st0 == "confident" and sid0 == truth,
                     "conf_wrong_before": st0 == "confident" and sid0 != truth,
                     "conf_correct_after": st1 == "confident" and sid1 == truth,
                     "conf_wrong_after": st1 == "confident" and sid1 != truth})
        print(rows[-1]["id"], "|", rows[-1]["before"], "->", rows[-1]["after"], "|", rows[-1]["flagged"])
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/prefix_guard_check.csv", index=False)
    if len(df):
        print(f"\nimages {len(df)} | flagged {int((df['flagged'] != '').sum())}")
        for c in ("conf_correct", "conf_wrong"):
            print(f"{c}: before {int(df[c + '_before'].sum())} -> after {int(df[c + '_after'].sum())}")
        print("(dev data, one pack per brand, dictionary contains the packs: NOT held-out)")


if __name__ == "__main__":
    main()