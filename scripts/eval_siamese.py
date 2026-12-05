import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.vision_branch.siamese import SiameseNetwork

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

FULL_TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORM])
PATCH_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.4, 0.9), ratio=(0.6, 1.6)),
    transforms.ToTensor(),
    NORM,
])

OPPOSITE = {"front": "back", "back": "front"}


class ImageNetBaseline(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SiameseNetwork().backbone
        self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))

    def forward_one(self, x):
        x = self.pool(self.backbone(x)).flatten(1)
        return F.normalize(x, p=2, dim=1)


def load_model(path: str) -> torch.nn.Module:
    model = SiameseNetwork().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def embed(model, img: Image.Image, tf) -> np.ndarray:
    x = tf(img).unsqueeze(0).to(device)
    e = model.forward_one(x).cpu().numpy().flatten()
    n = np.linalg.norm(e)
    return e / n if n > 0 else e


def top_classes(sims: np.ndarray, labels: np.ndarray, k: int = 3) -> list:
    out = []
    for j in np.argsort(-sims):
        if labels[j] not in out:
            out.append(labels[j])
            if len(out) == k:
                break
    return out


def score(queries, index_emb, index_labels):
    if not queries:
        return float("nan"), float("nan"), 0
    t1 = t3 = 0
    for q, true in queries:
        top = top_classes(index_emb @ q, index_labels, 3)
        t1 += top[0] == true
        t3 += true in top
    n = len(queries)
    return t1 / n, t3 / n, n


def evaluate(model, train_df, val_df, eval_seeds, n_patches):
    has_face = "face" in train_df.columns

    # ---- index from training images only ----
    emb, labels, faces = [], [], []
    for _, row in train_df.iterrows():
        img = Image.open(row["path"]).convert("RGB")
        emb.append(embed(model, img, FULL_TF))
        labels.append(str(row["class_id"]))
        faces.append(str(row["face"]) if has_face else "")
    index_emb, index_labels, index_faces = np.array(emb), np.array(labels), np.array(faces)

    # ---- deterministic parts: full + opposite-face ----
    full_q, misses, opp_hits1, opp_hits3, n_opp = [], [], 0, 0, 0
    val_imgs = []
    for _, row in val_df.iterrows():
        true = str(row["class_id"])
        img = Image.open(row["path"]).convert("RGB")
        val_imgs.append((img, true))
        e = embed(model, img, FULL_TF)
        full_q.append((e, true))
        pred = top_classes(index_emb @ e, index_labels, 1)[0]
        if pred != true:
            misses.append({"path": row["path"], "true": true, "pred": pred})

        if has_face and str(row["face"]) in OPPOSITE:
            mask = index_faces == OPPOSITE[str(row["face"])]
            if mask.any() and true in set(index_labels[mask]):
                top = top_classes(index_emb[mask] @ e, index_labels[mask], 3)
                n_opp += 1
                opp_hits1 += top[0] == true
                opp_hits3 += true in top

    f1, f3, nf = score(full_q, index_emb, index_labels)

    # ---- random patches: one result per eval seed ----
    patch = []
    for seed in eval_seeds:
        random.seed(seed)
        torch.manual_seed(seed)
        pq = [(embed(model, img, PATCH_TF), true)
              for img, true in val_imgs for _ in range(n_patches)]
        p1, p3, npch = score(pq, index_emb, index_labels)
        patch.append((seed, p1, p3, npch))

    return {
        "n_index": len(index_labels), "n_classes": len(set(index_labels)),
        "full": (f1, f3, nf),
        "opp": (opp_hits1 / n_opp if n_opp else float("nan"),
                opp_hits3 / n_opp if n_opp else float("nan"), n_opp),
        "patch": patch,
        "misses": misses,
    }


def group_name(name: str) -> str:
    return re.sub(r"_s\d+$", "", name)


def pm(vals) -> str:
    vals = [v for v in vals if not np.isnan(v)]
    if not vals:
        return "n/a"
    return f"{np.mean(vals):.1%} +- {np.std(vals):.1%}" if len(vals) > 1 else f"{vals[0]:.1%}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True, help="one or more .pth files")
    ap.add_argument("--baseline", action="store_true", help="also evaluate untrained ImageNet features")
    ap.add_argument("--train-csv", default="data/siamese_train_split.csv",
                    help="fallback if the model has no .config.json")
    ap.add_argument("--val-csv", default="data/siamese_val_split.csv")
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-patches", type=int, default=5, help="patches per held-out image per seed")
    ap.add_argument("--out-dir", default="results/eval")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(Path(m).stem, m) for m in args.model]
    if args.baseline:
        jobs.append(("imagenet_baseline", None))

    rows, summary = [], []
    for name, path in jobs:
        # choose split: model's own config first, else CLI defaults
        train_csv, val_csv = args.train_csv, args.val_csv
        if path:
            cfg_path = Path(path).with_suffix(".config.json")
            if cfg_path.exists():
                cfg = json.loads(cfg_path.read_text())
                train_csv = cfg.get("train_csv") or train_csv
                val_csv = cfg.get("val_csv") or val_csv

        train_df = pd.read_csv(train_csv)
        val_df = pd.read_csv(val_csv)
        train_df = train_df[train_df["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
        val_df = val_df[val_df["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)

        model = load_model(path) if path else ImageNetBaseline().to(device).eval()
        r = evaluate(model, train_df, val_df, args.eval_seeds, args.n_patches)

        pat1 = [p[1] for p in r["patch"]]
        pat3 = [p[2] for p in r["patch"]]
        summary.append({
            "model": name, "group": group_name(name), "split": Path(val_csv).name,
            "full_top1": r["full"][0], "full_top3": r["full"][1], "n_full": r["full"][2],
            "opp_top1": r["opp"][0], "opp_top3": r["opp"][1], "n_opp": r["opp"][2],
            "patch_top1": np.mean(pat1), "patch_top1_std": np.std(pat1),
            "patch_top3": np.mean(pat3),
        })
        for seed, p1, p3, npch in r["patch"]:
            rows.append({"model": name, "eval_seed": seed, "patch_top1": p1,
                         "patch_top3": p3, "n_patches": npch})
        pd.DataFrame(r["misses"]).to_csv(out_dir / f"{name}_misses.csv", index=False)

        print(f"\n{name}  (index {r['n_index']} imgs / {r['n_classes']} classes, "
              f"split={Path(val_csv).name}, random top-1 ~ {1 / r['n_classes']:.1%})")
        print(f"  full        top-1 {r['full'][0]:.1%}  top-3 {r['full'][1]:.1%}  n={r['full'][2]}")
        print(f"  opp-face    top-1 {r['opp'][0]:.1%}  top-3 {r['opp'][1]:.1%}  n={r['opp'][2]}")
        print(f"  patches     top-1 {pm(pat1)}  top-3 {pm(pat3)}  "
              f"({len(args.eval_seeds)} eval seeds x {r['patch'][0][3] // 1} queries)")
        print(f"  misses (full view): {len(r['misses'])} -> {out_dir / (name + '_misses.csv')}")

    sdf = pd.DataFrame(summary)
    sdf.to_csv(out_dir / "summary_per_model.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "patch_by_eval_seed.csv", index=False)

    # ---- aggregate across models in the same group ----
    print("\n" + "=" * 78)
    print("Per group (mean +- std across models, i.e. across training/split seeds)")
    print("=" * 78)
    print(f"{'group':<22}{'#':>3}  {'full top-1':>16}{'full top-3':>16}{'patch top-1':>16}{'opp top-1':>14}")
    for g, d in sdf.groupby("group", sort=False):
        print(f"{g:<22}{len(d):>3}  {pm(d['full_top1']):>16}{pm(d['full_top3']):>16}"
              f"{pm(d['patch_top1']):>16}{pm(d['opp_top1']):>14}")
    print(f"\nSaved CSVs to {out_dir}/")


if __name__ == "__main__":
    main()