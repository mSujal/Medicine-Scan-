"""Map products.csv 'category' to the proposal's five purposes (or 'other').
Run: python -m scripts.map_categories
 1st run : writes data/category_map.csv. Rows needing YOUR decision have an empty 'decision'.
 You      : fill 'decision' with one of the five names or 'other' (deliberate abstain case).
 2nd run : writes data/products_v2.csv with column category5, and lists anything still undecided.
Rule: a label is auto-mapped only when EVERY word in it is a direct synonym of ONE of the five.
Nothing else is guessed. 'decision' always overrides the automatic result.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

FIVE = ["Fever / Pain relief", "Cough / Cold", "Gastric / Antacid", "Antibiotic", "Allergy"]
VALID = set(FIVE) | {"other"}

# direct name matches only (the proposal's own words)
SYNONYM = {
    "fever": "Fever / Pain relief", "pain": "Fever / Pain relief",
    "cough": "Cough / Cold", "cold": "Cough / Cold",
    "gastric": "Gastric / Antacid", "antacid": "Gastric / Antacid",
    "antibiotic": "Antibiotic",
    "allergy": "Allergy",
}


def tokens(raw: str):
    return [t for t in re.split(r"[|/,;]", str(raw).lower()) if t.strip()]


def propose(raw: str):
    """-> (category or '', reason). '' means a manual decision is required."""
    toks = [t.strip() for t in tokens(raw)]
    if not toks:
        return "", "empty label"
    unknown = [t for t in toks if t not in SYNONYM]
    if unknown:
        return "", f"no direct match for: {unknown}"
    cats = {SYNONYM[t] for t in toks}
    if len(cats) > 1:
        return "", f"label spans several categories: {sorted(cats)}"
    return cats.pop(), "direct synonym"


def review_flags(row):
    flags = []
    notes = str(row.get("notes", "")).lower()
    if "out_of_scope" in notes:
        flags.append("notes says out_of_scope")
    if "not_explicit_scope" in notes:
        flags.append("notes says not_explicit_scope")
    pop = [t for t in tokens(row.get("purpose_on_pack", "")) if t.strip() not in ("none", "")]
    if len(pop) > 1:
        flags.append("pack lists several purposes: " + "|".join(t.strip() for t in pop))
    if len([t for t in str(row.get("ingredients", "")).split("|") if t.strip()]) > 1:
        flags.append("combination product")
    return "; ".join(flags)


def main():
    prod = pd.read_csv(DATA / "products.csv", dtype=str).fillna("")
    for c in prod.columns:
        prod[c] = prod[c].str.strip()
    map_path = DATA / "category_map.csv"
    old = pd.read_csv(map_path, dtype=str).fillna("") if map_path.exists() else None
    prev = dict(zip(old.strip_id, old.decision)) if old is not None else {}

    rows = []
    for _, r in prod.iterrows():
        auto, why = propose(r.category)
        flag = review_flags(r)
        decision = prev.get(r.strip_id, "").strip()
        final = decision or auto
        if decision and decision not in VALID:
            sys.exit(f"{r.strip_id}: decision '{decision}' is not one of {sorted(VALID)}")
        status = ("DECIDED" if decision else ("AUTO+REVIEW" if auto and flag else ("AUTO" if auto else "NEEDS_DECISION")))
        rows.append({"strip_id": r.strip_id, "brand": r.brand, "ingredients": r.ingredients,
                     "category_old": r.category, "purpose_on_pack": r.purpose_on_pack,
                     "notes": r.notes, "auto_category": auto, "auto_reason": why,
                     "review_flags": flag, "status": status, "decision": decision, "final": final})
    m = pd.DataFrame(rows)
    m.to_csv(map_path, index=False)

    print("status counts:", m.status.value_counts().to_dict())
    need = m[m.final == ""]
    print(f"\n== {len(need)} rows NEED YOUR DECISION (edit 'decision' in data/category_map.csv)")
    for _, r in need.iterrows():
        print(f"  {r.strip_id:5} {r.brand:15} old='{r.category_old}' | pack says '{r.purpose_on_pack}' | "
              f"ingredients: {r.ingredients} | {r.auto_reason}")
    rev = m[(m.final != "") & (m.review_flags != "") & (m.decision == "")]
    print(f"\n== {len(rev)} auto-mapped rows with review flags (confirm or override via 'decision')")
    for _, r in rev.iterrows():
        print(f"  {r.strip_id:5} {r.brand:15} -> {r.final:20} flags: {r.review_flags}")

    if len(need) == 0:
        out = prod.merge(m[["strip_id", "final"]], on="strip_id").rename(columns={"final": "category5"})
        out.to_csv(DATA / "products_v2.csv", index=False)
        print("\nwrote data/products_v2.csv. category5 counts:")
        print(out.category5.value_counts().to_string())
        print("(rows marked 'other' are deliberate abstain cases, not part of the five-class classifier)")
    else:
        print("\nproducts_v2.csv NOT written until every row has a category.")


if __name__ == "__main__":
    main()