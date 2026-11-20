"""Audit data/products.csv + data/labels.csv + data/reference_db.csv BEFORE any training.
Run: python -m scripts.audit_data
Writes results/data_audit.csv (one row per pack). Reads only; changes no data.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"


def _clean(df):
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()
    return df


def pack_status(sides):
    s = set(sides)
    if {"back", "front"} <= s:
        return "paired"
    if s == {"bottle"}:
        return "bottle_views" if len(sides) >= 2 else "bottle_single"
    if s == {"back"}:
        return "back_only"
    if s == {"front"}:
        return "front_only"
    return "other"


def ingredient_tokens(cell):
    return [t.strip().lower() for t in cell.split("|") if t.strip() and t.strip().upper() != "TODO"]


def main():
    prod = _clean(pd.read_csv(DATA / "products.csv", dtype=str).fillna(""))
    lab = _clean(pd.read_csv(DATA / "labels.csv", dtype=str).fillna(""))
    ref = _clean(pd.read_csv(DATA / "reference_db.csv", dtype=str).fillna(""))

    print(f"products.csv: {len(prod)} packs | labels.csv: {len(lab)} images | "
          f"reference_db.csv: {len(ref)} rows, {ref['ingredient'].nunique()} ingredients")
    print("packs by form:", prod["form"].value_counts().to_dict())
    print("images by side:", lab["side"].value_counts().to_dict())

    # --- integrity
    issues = []
    dup = prod[prod.duplicated("strip_id", keep=False)]
    if len(dup):
        issues.append(f"duplicate strip_id in products: {sorted(dup.strip_id.unique())}")
    no_prod = sorted(set(lab.strip_id) - set(prod.strip_id))
    if no_prod:
        issues.append(f"labels without a products row: {no_prod}")
    no_img = sorted(set(prod.strip_id) - set(lab.strip_id))
    if no_img:
        issues.append(f"products without any image row: {no_img}")
    missing_files = [p for p in lab.image_path if not (ROOT / p).exists()]
    if missing_files:
        issues.append(f"{len(missing_files)}/{len(lab)} image files NOT found on disk, e.g. {missing_files[:3]}")
    dup_paths = lab[lab.duplicated("image_path", keep=False)]
    if len(dup_paths):
        issues.append(f"image_path used twice: {sorted(dup_paths.image_path.unique())}")

    # --- per pack table
    rows = []
    for _, p in prod.iterrows():
        g = lab[lab.strip_id == p.strip_id]
        sides = list(g.side)
        ing = ingredient_tokens(p.ingredients)
        ref_names = [r.lower() for r in ref.ingredient.unique()]
        covered = [any(i == r or i.startswith(r + ' ') for r in ref_names) for i in ing]  # whole-word, so 'pheniramine' does not cover 'chlorpheniramine'
        rows.append({
            "strip_id": p.strip_id, "brand": p.brand, "form": p.form,
            "n_images": len(g), "sides": "+".join(sorted(sides)),
            "status": pack_status(sides) if sides else "no_images",
            "category_raw": p.category, "n_ingredients": len(ing),
            "ingredients_missing_from_reference_db": "|".join(i for i, c in zip(ing, covered) if not c),
            "readable": p.readable, "notes": p.notes,
        })
    audit = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    audit.to_csv(OUT / "data_audit.csv", index=False)

    print("\n== pairing status (packs):", audit.status.value_counts().to_dict())
    for st in ["back_only", "front_only", "bottle_views", "bottle_single", "no_images"]:
        sub = audit[audit.status == st]
        if len(sub):
            print(f"   {st}: {list(sub.strip_id + ' ' + sub.brand)}")

    per_brand = prod.groupby(prod.brand.str.lower()).strip_id.nunique()
    print(f"\n== packs per brand: distinct brands={len(per_brand)}, "
          f"brands with >=2 packs={(per_brand >= 2).sum()}, max packs/brand={per_brand.max()}")
    if per_brand.max() < 2:
        print("   !! every brand has exactly ONE pack. A split BY PACK leaves no brand in both train and test,"
              "\n      so brand-level CNN accuracy on unseen packs of a trained brand cannot be measured.")

    print("\n== raw category values (products.csv, before mapping):")
    print(prod.category.value_counts().to_string())
    print("\n== readable:", prod.readable.value_counts().to_dict())

    miss = audit[audit.ingredients_missing_from_reference_db != ""]
    print(f"\n== packs with ingredients not in reference_db.csv: {len(miss)}/{len(audit)}")
    allmiss = sorted({i for s in miss.ingredients_missing_from_reference_db for i in s.split("|") if i})
    print("   missing ingredient strings:", allmiss)
    todo = prod[(prod.ingredients.str.upper().str.contains("TODO")) | (prod.strengths.str.upper().str.contains("TODO"))
                | (prod.manufacturer.str.upper() == "TODO") | (prod.category.str.upper() == "TODO")]
    print(f"   rows with TODO in manufacturer/ingredients/strengths/category: {list(todo.strip_id)}")

    if issues:
        print("\n== INTEGRITY ISSUES")
        for i in issues:
            print("  -", i)
    print(f"\nwrote {OUT / 'data_audit.csv'}")


if __name__ == "__main__":
    main()