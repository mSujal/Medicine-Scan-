"""Text-branch handoff + repo audit. DRY RUN by default.
  python -m scripts.text_branch_handoff            audit + gates + writes HANDOFF_STATE.md
  python -m scripts.text_branch_handoff --apply    also MOVES archive candidates into archive/ (reversible)
  --skip-tests / --skip-ocr make it faster."""
import argparse
import ast
import datetime
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

ARCHIVE_SRC = {"src/text_final_seq.py"}
ARCHIVE_SCRIPTS = {"scripts/debug_r016.py", "scripts/par_vs_seq.py", "scripts/handoff_snapshot.py"}
KEEP_SCRIPTS = {"scripts/text_final_check.py", "scripts/text_branch_final.py", "scripts/ocr_variants_check.py",
                "scripts/ing_policy_check.py", "scripts/ing_evidence.py", "scripts/ocr_sweep.py",
                "scripts/audit_data.py", "scripts/map_categories.py", "scripts/text_branch_eval.py",
                "scripts/front_calibrate.py", "scripts/failure_table.py", "scripts/text_branch_handoff.py"}
DATA = ["data/products.csv", "data/labels.csv", "data/category_map.csv", "data/split.csv",
        "data/reference_db.csv", "data/front_ref.npz"]
DATA_REQUIRED = {"data/products.csv", "data/labels.csv", "data/category_map.csv"}

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
ap.add_argument("--skip-tests", action="store_true")
ap.add_argument("--skip-ocr", action="store_true")
args = ap.parse_args()

L = []


def say(s=""):
    print(s)
    L.append(s)


def git(*a):
    try:
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def pyfiles():
    fs = []
    for d in ("src", "scripts", "tests"):
        fs += sorted(str(p) for p in Path(d).glob("*.py"))
    if Path("app.py").exists():
        fs.append("app.py")
    return fs


def imports_of(path, bad):
    out = set()
    try:
        tree = ast.parse(Path(path).read_text())
    except SyntaxError as e:
        bad.append(f"{path}: {e}")
        return out
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.startswith("src."):
                    out.add(a.name)
        elif isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("src"):
            if n.module == "src":
                out |= {"src." + a.name for a in n.names}
            else:
                out.add(n.module)
    return {m.replace(".", "/") + ".py" for m in out if Path(m.replace(".", "/") + ".py").exists()}


def reach_from(start, deps):
    seen, todo = set(), [start]
    while todo:
        f = todo.pop()
        if f not in seen:
            seen.add(f)
            todo += list(deps.get(f, ()))
    return seen


def run_pytest():
    p = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
    lines = [x for x in p.stdout.strip().splitlines() if x.strip()]
    return p.returncode == 0, (lines[-1] if lines else "no output")


def config_gate():
    import yaml
    cfg = yaml.safe_load(open("config.yaml"))
    probs = []
    d = cfg.get("decision", {})
    for k in ("min_score", "possible_score", "min_margin"):
        if k not in d:
            probs.append(f"decision.{k} missing")
    sh = cfg.get("upscale", {}).get("sharpen", {})
    if "amount" not in sh or "amounr" in sh:
        probs.append("upscale.sharpen.amount missing or typo 'amounr' present")
    if "temperature" not in cfg.get("front", {}):
        probs.append("front.temperature missing")
    text = "\n".join(Path(f).read_text() for f in pyfiles())
    dead = [k for k in cfg if f'"{k}"' not in text and f"'{k}'" not in text]
    return probs, dead, cfg


def smoke():
    try:
        import numpy as np
        import pandas as pd
        import yaml
        from PIL import Image, ImageOps
        from src.core.B2_names import load_brand_names
        from src.core.B3_composition import build_ingredient_index
        from src.text.text_final import run_text_final
        cfg = yaml.safe_load(open("config.yaml"))
        bn = load_brand_names("data/products.csv")
        idx = build_ingredient_index("data/products.csv")
        sid, csv = "r010", "results/text_final_per_image.csv"
        if os.path.exists(csv):
            d = pd.read_csv(csv)
            ok = d[(d.form == "strip") & (d.confident == 1)]
            if len(ok):
                sid = ok.iloc[0].strip_id
        lab = pd.read_csv("data/labels.csv", dtype=str).fillna("")
        row = lab[(lab.strip_id == sid) & (lab.side == "back")].iloc[0]
        img = np.asarray(ImageOps.exif_transpose(Image.open(row.image_path)).convert("L"))
        t0 = time.perf_counter()
        r = run_text_final(img, cfg, bn, idx)
        dt = time.perf_counter() - t0
        top = r["brand_candidates"][0]["name"] if r["brand_candidates"] else None
        expect = [n for n, s in bn.items() if s == sid][0]
        return top == expect, (f"{sid}: top={top} expected={expect} {dt:.1f}s rotations={r['rotations_used']} "
                               f"ingredients={[i['ingredient'] for i in r['ingredients']]}")
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def frozen_numbers():
    import pandas as pd
    p = "results/text_final_per_image.csv"
    if not os.path.exists(p):
        return ["results/text_final_per_image.csv missing: rerun python -m scripts.text_final_check"]
    d = pd.read_csv(p)
    out = []
    for form, g in d.groupby("form"):
        out.append(f"{form}: images {len(g)} | brand hit {int(g.hit.sum())} | confident {int(g.confident.sum())} | "
                   f"confident-wrong {int(g.confident_wrong.sum())} | ingredients {int(g.ing_found.sum())}/"
                   f"{int(g.ing_total.sum())} (extra {int(g.ing_extra.sum())})")
    out.append("brand misses: " + ", ".join(f"{r.strip_id}({r.brand})" for r in d[d.hit == 0].itertuples()))
    return out


# ---------------------------------------------------------------- audit
files = pyfiles()
bad = []
deps = {f: imports_of(f, bad) for f in files}
importers = {}
for f, ds in deps.items():
    for m in ds:
        importers.setdefault(m, set()).add(f)
reach = reach_from("app.py", deps) if Path("app.py").exists() else set()
size = {f: Path(f).stat().st_size for f in files}

cls = {}
for f in files:
    if f.endswith("__init__.py"):
        cls[f] = ("KEEP", "package marker")
    elif size[f] == 0:
        cls[f] = ("ARCHIVE", "empty file")
    elif f.startswith("src/"):
        imps = importers.get(f, set())
        if f in ARCHIVE_SRC:
            cls[f] = ("ARCHIVE", "backup / superseded")
        elif f in reach:
            cls[f] = ("KEEP", "on the app.py path")
        elif not imps:
            cls[f] = ("ARCHIVE", "imported by nothing")
        else:
            cls[f] = ("REVIEW", "used only by: " + ", ".join(sorted(imps)))
    elif f.startswith("scripts/"):
        if f in ARCHIVE_SCRIPTS:
            cls[f] = ("ARCHIVE", "one-off debug / superseded")
        elif f in KEEP_SCRIPTS or Path(f).name.startswith("exp"):
            cls[f] = ("KEEP", "produced a reported result or is a data tool")
        else:
            cls[f] = ("REVIEW", "not classified: keep only if it reproduces a result you report")
    elif f.startswith("tests/"):
        cls[f] = ("KEEP", "test")
    else:
        cls[f] = ("KEEP", "entry point")

# never archive something a kept file still imports
for f in [x for x, (c, _) in cls.items() if c == "ARCHIVE"]:
    keepers = [i for i in importers.get(f, set()) if cls.get(i, ("KEEP",))[0] != "ARCHIVE"]
    if keepers:
        cls[f] = ("REVIEW", "wanted archived but still imported by " + ", ".join(sorted(keepers)))
arch = sorted(f for f, (c, _) in cls.items() if c == "ARCHIVE" and not f.endswith("__init__.py"))

say("# MediScan handoff (generated %s)" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
say("git HEAD: %s | branch: %s" % (git("rev-parse", "--short", "HEAD") or "none", git("branch", "--show-current") or "?"))
st = git("status", "--porcelain").splitlines()
say("git status: %d modified/deleted, %d untracked" % (sum(1 for x in st if not x.startswith("??")), sum(1 for x in st if x.startswith("??"))))
say()
say("## files (static import analysis from app.py; dynamic imports are not seen)")
for c in ("KEEP", "REVIEW", "ARCHIVE"):
    say(f"-- {c}")
    for f in files:
        if cls[f][0] == c and not f.endswith("__init__.py"):
            say(f"   {f:42s} {size[f]:6d} B  {cls[f][1]}")
if bad:
    say("-- SYNTAX ERRORS")
    for b in bad:
        say("   " + b)

say()
say("## gates")
gates = {}
empty = [f for f in files if size[f] == 0 and not f.endswith("__init__.py")]
gates["G1 no empty or unparsable .py files"] = (not empty and not bad, f"empty={empty} syntax_errors={len(bad)}")
try:
    probs, dead, cfg = config_gate()
    gates["G2 config sanity"] = (not probs, "; ".join(probs) or "ok")
    say("config dead top-level keys (never referenced in code): %s" % (dead or "none"))
    say("config decision: %s | front: %s | fusion: %s" % (cfg.get("decision"), cfg.get("front"), cfg.get("fusion")))
except Exception as e:
    gates["G2 config sanity"] = (False, f"{type(e).__name__}: {e}")
miss = [p for p in DATA if not Path(p).exists()]
gates["G3 required data files"] = (not (set(miss) & DATA_REQUIRED), "missing: %s" % (miss or "none"))
if not args.skip_tests:
    gates["G4 pytest"] = run_pytest()
if not args.skip_ocr:
    gates["G5 OCR smoke test (real Tesseract run)"] = smoke()
for k, (ok, msg) in gates.items():
    say(f"[{'PASS' if ok else 'FAIL'}] {k}: {msg}")

say()
say("## frozen text branch (settings are what the code does; numbers are read from results CSV)")
say("B0 upscale: bicubic to min_long_side, max 2400, sharpen OFF on the OCR path")
say("B1 OCR: Tesseract eng, psm 11, CLAHE clip 2.5 tile 8x8, 4 rotations in parallel, plus ONE gray psm-11 pass at the best rotation (ingredients)")
say("B2 names: Damerau-Levenshtein n-grams, min_len 4, candidate floor 0.75")
say("B3 composition: dictionary/rules. B4/decision: confident / possible / abstain tiers from config.yaml")
for x in frozen_numbers():
    say(x)
say("NOTE: results CSV came from the sequential early-exit version; parallel gave identical answers on 6 images only.")
say("ALL NUMBERS ARE DEV, NOT HELD-OUT: 24 packs, one per brand, dictionary contains the eval packs.")
say()
say("## known limits (from your terminal outputs)")
say("- unread brand text on: allegra, armetro, primol, set, zoxafen, chymoral forte, bottles tusqdm/tusqx; 'set' is blocked by min_len=4 and its OCR is noise")
say("- b004 returns almox at 0.80 (possible-tier, wrong); synthetic r016@25% legibility returned pantop (exact token 'pantop')")
say("- front branch only matches near-copies of stored photos (real second photo ranked 6th/8th of 21); F1 crop untested at scale")
say("- ingredient evidence is NOT used for brand identity (5/28 open-set false accepts at 1.0; 5 pack pairs share identical ingredient sets)")
say("- not done: learned fusion, BERT correction (exp 5), ESPCN/EDSR, Android app. Category TODOs unfilled by design.")
say("- B1_OCR.read_text is not on the frozen path (ocr_multi calls pytesseract directly): decide after the demo")

if args.apply:
    say()
    say("## --apply: moving %d files to archive/ (move them back to undo)" % len(arch))
    for f in arch:
        dst = Path("archive") / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(f, str(dst))
        say(f"   moved {f} -> {dst}")
    if not args.skip_tests:
        ok, msg = run_pytest()
        say(f"[{'PASS' if ok else 'FAIL'}] pytest after moves: {msg}")
else:
    say()
    say("## dry run: would archive %d files: %s" % (len(arch), arch or "none"))

allok = all(ok for ok, _ in gates.values())
say()
say("TEXT BRANCH GATE: " + ("PASS" if allok else "FAIL (see above)"))
Path("HANDOFF_STATE.md").write_text("\n".join(L) + "\n")
print("wrote HANDOFF_STATE.md")
