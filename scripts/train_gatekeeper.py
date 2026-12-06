from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import load_config, resolve_path
from src.vision_branch.gatekeeper import GatekeeperModel
from src.vision_branch.gatekeeper_inference import LABELS
from src.vision_branch.loading import device
from src.vision_branch.transforms import INPUT_SIZE, NORM, eval_transform


EPOCHS: int = 15
BATCH_SIZE: int = 16
LR: float = 1e-4
VAL_FRAC: float = 0.15
SEED: int = 42
WORKERS: int = 0
PRETRAINED: bool = True
CSV_PATH: str = ""
NOT_MEDICINE_DIR: str = "data/raw/not_medicine"

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
NAMES = [LABELS[i] for i in sorted(LABELS)]


class GatekeeperDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            img = Image.open(row["path"]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE))
        if self.transform:
            img = self.transform(img)
        return img, int(row["label"])


def build_dataframe(csv_path: str, not_medicine_dir: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    face_df = df[df["face"].isin(["front", "back"])].copy()
    face_df["label"] = face_df["face"].map({"front": 0, "back": 1})
    if "pack_id" not in face_df.columns:
        face_df["pack_id"] = None

    nm_dir = Path(not_medicine_dir)
    files = [p for p in nm_dir.glob("*.*") if p.suffix.lower() in IMG_EXT] if nm_dir.exists() else []
    nm_df = pd.DataFrame({"path": [str(p) for p in files], "label": 2, "pack_id": None})

    final = pd.concat([face_df[["path", "label", "pack_id"]], nm_df]).reset_index(drop=True)
    final = final[final["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    return final


def split_groups(df: pd.DataFrame, val_frac: float, seed: int):
    group = df["pack_id"].where(df["pack_id"].notna(), df["path"]).astype(str)
    groups = sorted(group.unique())
    random.Random(seed).shuffle(groups)
    n_val = max(1, int(round(len(groups) * val_frac)))
    val_groups = set(groups[:n_val])
    is_val = group.isin(val_groups)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


@torch.no_grad()


def evaluate(model, loader):
    model.eval()
    correct = torch.zeros(3)
    total = torch.zeros(3)
    for imgs, labels in loader:
        preds = model(imgs.to(device)).argmax(dim=1).cpu()
        for c in range(3):
            m = labels == c
            total[c] += m.sum()
            correct[c] += (preds[m] == c).sum()
    overall = float(correct.sum() / max(1, total.sum()))
    per_class = {NAMES[c]: (float(correct[c] / total[c]) if total[c] > 0 else float("nan")) for c in range(3)}
    return overall, per_class


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(resolve_path(cfg, "gatekeeper_model")),
                    help="where to write the .pth")
    ap.add_argument("--full", action="store_true", help="train on everything, no validation split")
    ap.add_argument("--dry-run", action="store_true",
                    help="build the dataframe, print counts + split sizes, exit")
    args = ap.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)

    csv_path = CSV_PATH or str(resolve_path(cfg, "visual_labels"))
    final_df = build_dataframe(csv_path, NOT_MEDICINE_DIR)
    counts = final_df["label"].value_counts().to_dict()
    print(f"Total valid images: {len(final_df)}  "
          f"(front={counts.get(0, 0)}, back={counts.get(1, 0)}, not_medicine={counts.get(2, 0)})")
    if counts.get(2, 0) == 0:
        print(f"WARNING: no 'not medicine' images found. The model can never predict class 2. "
              f"Add images to {NOT_MEDICINE_DIR}.")

    if args.full:
        train_df, val_df = final_df, None
    else:
        train_df, val_df = split_groups(final_df, VAL_FRAC, SEED)
        print(f"Split: {len(train_df)} train / {len(val_df)} validation")

    if args.dry_run:
        print(f"\nDry run. Would train on {len(train_df)}"
              + (f" and validate on {len(val_df)}" if val_df is not None else "")
              + f" for {EPOCHS} epochs at batch={BATCH_SIZE} lr={LR} (pretrained={PRETRAINED}).")
        print(f"Output would be: {args.out}")
        return

    train_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        NORM,
    ])
    train_loader = DataLoader(GatekeeperDataset(train_df, train_tf),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=WORKERS)
    val_loader = (DataLoader(GatekeeperDataset(val_df, eval_transform()),
                             batch_size=BATCH_SIZE, num_workers=WORKERS)
                  if val_df is not None else None)

    model = GatekeeperModel(pretrained=PRETRAINED).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history, best_acc = [], -1.0

    print(f"\nTraining on {device} for {EPOCHS} epochs...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / max(1, len(train_loader))

        row = {"epoch": epoch + 1, "train_loss": avg_loss}
        msg = f"Epoch {epoch + 1:02d}/{EPOCHS} | train loss {avg_loss:.4f}"
        if val_loader is not None:
            acc, per_class = evaluate(model, val_loader)
            row.update(val_acc=acc, **{f"val_acc_{k}": v for k, v in per_class.items()})
            msg += f" | val acc {acc:.3f} " + " ".join(f"{k}={v:.2f}" for k, v in per_class.items())
            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), out_path)
        history.append(row)
        print(msg)

    if val_loader is None:
        torch.save(model.state_dict(), out_path)
        print(f"\nSaved final weights to {out_path} (no validation split)")
    else:
        print(f"\nSaved best-validation weights (acc {best_acc:.3f}) to {out_path}")
        print(f"Re-check with: python -m scripts.eval_gatekeeper --ckpt {out_path}")
    pd.DataFrame(history).to_csv(out_path.with_suffix(".history.csv"), index=False)

if __name__ == "__main__":
    main()
