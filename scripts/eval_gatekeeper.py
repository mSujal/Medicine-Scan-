from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from scripts.train_gatekeeper import (
    NAMES,
    GatekeeperDataset,
    build_dataframe,
    evaluate,
    split_groups,
)
from src.config import load_config, resolve_path
from src.vision_branch.gatekeeper_inference import load_model
from src.vision_branch.loading import device
from src.vision_branch.transforms import eval_transform


def confusion_matrix(y_true: list[int], y_pred: list[int], n: int = 3) -> np.ndarray:
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(resolve_path(cfg, "visual_labels")))
    ap.add_argument("--not-medicine-dir", default="data/raw/not_medicine")
    ap.add_argument("--ckpt", default=str(resolve_path(cfg, "gatekeeper_model")))
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument(
        "--dump", default=None, help="write per-image predictions to this CSV"
    )
    args = ap.parse_args()

    df = build_dataframe(args.csv, args.not_medicine_dir)
    _, val_df = split_groups(df, args.val_frac, args.seed)
    if len(val_df) == 0:
        raise SystemExit(
            "No validation rows. Lower --val-frac or check the CSV / not-medicine dir."
        )

    model = load_model(args.ckpt)
    loader = DataLoader(
        GatekeeperDataset(val_df, eval_transform()),
        batch_size=args.batch_size,
        shuffle=False,
    )

    overall, per_class = evaluate(model, loader)

    model.eval()
    y_true, y_pred, rows = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            probs = torch.softmax(model(imgs.to(device)), dim=1).cpu()
            preds = probs.argmax(dim=1)
            for i, (t, p) in enumerate(zip(labels.tolist(), preds.tolist())):
                y_true.append(t)
                y_pred.append(p)
                rows.append(
                    {
                        "path": val_df.iloc[len(rows)]["path"],
                        "true": NAMES[t],
                        "pred": NAMES[p],
                        "conf": float(probs[i, p].item()),
                    }
                )

    cm = confusion_matrix(y_true, y_pred)
    print(
        f"\nHeld-out set: {len(val_df)} images (val_frac={args.val_frac}, seed={args.seed})"
    )
    print(f"Overall accuracy: {overall:.3f}\n")
    print("Per class:")
    for k, v in per_class.items():
        print(f"  {k:14s} {v:.3f}" if v == v else f"  {k:14s} n/a (no rows)")
    print("\nConfusion matrix (rows=true, cols=pred):")
    print("            " + "".join(f"{n:>12s}" for n in NAMES))
    for i, n in enumerate(NAMES):
        print(f"  {n:10s}" + "".join(f"{cm[i, j]:>12d}" for j in range(3)))

    nm = per_class.get("not_medicine", float("nan"))
    if nm == nm and nm >= 0.90:
        print(
            f"\nVerdict: not_medicine recall {nm:.2f} >= 0.90 — safe to enable "
            f"(set gatekeeper.enabled: true in config.yaml)."
        )
    else:
        print(
            f"\nVerdict: not_medicine recall {nm:.2f} < 0.90 — do NOT enable yet. "
            f"Add more negatives to data/raw/not_medicine/ and retrain."
        )

    if args.dump:
        pd.DataFrame(rows).to_csv(args.dump, index=False)
        print(f"Per-image predictions written to {args.dump}")

if __name__ == "__main__":
    main()
