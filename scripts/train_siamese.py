import argparse
import json
import math
import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.vision_branch.loading import device
from src.vision_branch.siamese import SiameseNetwork
from src.vision_branch.transforms import INPUT_SIZE, NORM


NUM_WORKERS = 4
DEFAULT_FREEZE = 10
MIN_IMGS_FOR_VAL = 3
SPLIT_SEED = 42
OPPOSITE = {"front": "back", "back": "front"}


class MedicineDataset(Dataset):
    def __init__(self, df, n_patches=3, p_cross_face=0.3, size=INPUT_SIZE):
        self.df = df.reset_index(drop=True)
        self.n_views = 1 + n_patches
        self.p_cross_face = p_cross_face
        self.has_face = "face" in self.df.columns
        self.by_class = {c: g for c, g in self.df.groupby("class_id")}
        self.classes = list(self.by_class)

        self.full_tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomRotation(25),
            transforms.ColorJitter(0.3, 0.3, 0.3),
            transforms.ToTensor(),
            NORM,
        ])

        self.patch_tf = transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.4, 0.9), ratio=(0.6, 1.6)),
            transforms.RandomRotation(25),
            transforms.ColorJitter(0.3, 0.3, 0.3),
            transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),
            transforms.ToTensor(),
            NORM,
        ])

    def __len__(self):
        return len(self.df) * self.n_views * 2

    def _pick_negative(self, cls, face=None):
        g = self.by_class[cls]
        if face is not None and self.has_face:
            same = g[g["face"] == face]
            if len(same):
                g = same
        return g.iloc[random.randrange(len(g))]

    def _pick_positive(self, anchor, cross: bool):
        g = self.by_class[anchor["class_id"]]
        g_other = g[g.index != anchor.name]
        if len(g_other) == 0:
            return anchor

        if self.has_face:
            face = anchor["face"]
            if cross and face in OPPOSITE:
                cand = g_other[g_other["face"] == OPPOSITE[face]]
                if len(cand):
                    return cand.iloc[random.randrange(len(cand))]
            if not cross:
                cand = g_other[g_other["face"] == face]
                if len(cand):
                    return cand.iloc[random.randrange(len(cand))]

        return g_other.iloc[random.randrange(len(g_other))]

    def _load(self, path, as_patch):
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            return None
        return (self.patch_tf if as_patch else self.full_tf)(img)

    def __getitem__(self, index):
        is_same = index % 2 == 0
        pair_idx = index // 2
        row1 = self.df.iloc[pair_idx // self.n_views]
        patch1 = (pair_idx % self.n_views) != 0
        face1 = row1["face"] if self.has_face else None

        if is_same:
            cross = random.random() < self.p_cross_face
            row2 = self._pick_positive(row1, cross)
            target = 1.0
        else:
            other = random.choice([c for c in self.classes if c != row1["class_id"]])
            row2 = self._pick_negative(other, face1)
            target = -1.0
        patch2 = random.random() > 1 / self.n_views

        t1 = self._load(row1["path"], patch1)
        t2 = self._load(row2["path"], patch2)
        if t1 is None or t2 is None:

            return self.__getitem__(random.randrange(len(self)))
        return t1, t2, torch.tensor(target)


def split_df(df: pd.DataFrame, seed: int = SPLIT_SEED, min_imgs: int = MIN_IMGS_FOR_VAL):
    df = df.reset_index(drop=True)
    rng = random.Random(seed)
    use_pack = "pack_id" in df.columns and df["pack_id"].notna().any()
    val_idx = []
    for _, g in df.groupby("class_id"):
        if len(g) < min_imgs:
            continue
        if use_pack:
            key = g["pack_id"].where(g["pack_id"].notna(), g["path"]).astype(str)
            packs = sorted(key.unique())
            if len(packs) < 2:
                continue
            chosen = rng.choice(packs)
            val_idx.extend(g.index[key == chosen])
        else:
            val_idx.append(rng.choice(list(g.index)))
    val_df = df.loc[val_idx].reset_index(drop=True)
    train_df = df.drop(val_idx).reset_index(drop=True)
    return train_df, val_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/visual_train_labels.csv")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--total-pairs", type=int, default=None,
                    help="if set, overrides --epochs so every config sees ~this many pairs")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--p-cross-face", type=float, default=0.3)
    ap.add_argument("--n-patches", type=int, default=3)
    ap.add_argument("--freeze", type=int, default=DEFAULT_FREEZE,
                    help="freeze backbone layers [0:FREEZE]; 0 trains everything")
    ap.add_argument("--seed", type=int, default=42, help="training seed")
    ap.add_argument("--split-seed", type=int, default=SPLIT_SEED,
                    help="seed for choosing the held-out images (vary it to test split luck)")
    ap.add_argument("--split-tag", default="",
                    help="suffix for split CSVs, e.g. _s1 -> data/siamese_train_split_s1.csv")
    ap.add_argument("--out", default="results/siamese_patch.pth")
    ap.add_argument("--full", action="store_true",
                    help="train on ALL images (no held-out split) for the final model")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("Loading data...")
    df = pd.read_csv(args.csv)
    valid_df = df[df["path"].apply(lambda x: Path(x).exists())].reset_index(drop=True)
    print(f"Found {len(valid_df)} valid images across {valid_df['class_id'].nunique()} classes")

    train_csv = val_csv = None
    if args.full:
        train_df = valid_df
        print("--full: training on all images, no validation split.")
    else:
        train_df, val_df = split_df(valid_df, seed=args.split_seed)
        Path("data").mkdir(exist_ok=True)
        train_csv = f"data/siamese_train_split{args.split_tag}.csv"
        val_csv = f"data/siamese_val_split{args.split_tag}.csv"
        train_df.to_csv(train_csv, index=False)
        val_df.to_csv(val_csv, index=False)
        print(f"Split (seed {args.split_seed}): {len(train_df)} train / {len(val_df)} held-out "
              f"({len(val_df)} classes have a validation image)")
        print(f"Saved {train_csv} and {val_csv}")

    dataset = MedicineDataset(train_df, n_patches=args.n_patches, p_cross_face=args.p_cross_face)
    pairs_per_epoch = len(dataset)
    epochs = args.epochs
    if args.total_pairs is not None:
        epochs = max(1, math.ceil(args.total_pairs / pairs_per_epoch))

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=NUM_WORKERS > 0,
    )

    model = SiameseNetwork().to(device)

    if args.freeze > 0:
        for p in model.backbone[: args.freeze].parameters():
            p.requires_grad = False
        print(f"Froze backbone layers [0:{args.freeze}]")
    else:
        print("No layers frozen (training full network)")

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}")

    config = {
        "n_patches": args.n_patches,
        "freeze": args.freeze,
        "p_cross_face": args.p_cross_face,
        "epochs": epochs,
        "pairs_per_epoch": pairs_per_epoch,
        "total_pairs": epochs * pairs_per_epoch,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "train_csv": train_csv,
        "val_csv": val_csv,
        "full": args.full,
        "train_images": len(train_df),
        "out": args.out,
    }
    print("Config:", json.dumps(config))

    criterion = nn.CosineEmbeddingLoss(margin=0.3)
    optimizer = optim.Adam(trainable, lr=args.lr)

    print(f"Training on {device} for {epochs} epochs...")
    history = []
    for epoch in range(epochs):
        model.train()
        if args.freeze > 0:

            model.backbone[: args.freeze].eval()

        total_loss = 0.0
        for img1, img2, target in dataloader:
            img1, img2, target = img1.to(device), img2.to(device), target.to(device)

            optimizer.zero_grad()
            emb1, emb2 = model(img1, img2)
            loss = criterion(emb1, emb2, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg = total_loss / len(dataloader)
        history.append(avg)
        print(f"Epoch {epoch + 1}/{epochs} | Loss: {avg:.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    pd.DataFrame({"epoch": range(1, epochs + 1), "loss": history}).to_csv(
        out_path.with_suffix(".loss.csv"), index=False
    )
    out_path.with_suffix(".config.json").write_text(json.dumps(config, indent=2))
    print(f"Model saved to {out_path}")

if __name__ == "__main__":
    main()
