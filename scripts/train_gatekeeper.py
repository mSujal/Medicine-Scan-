from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.vision_branch.gatekeeper import GatekeeperModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GatekeeperDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            img = Image.open(row["path"]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224))

        if self.transform:
            img = self.transform(img)
        return img, row["label"]


if __name__ == "__main__":
    df = pd.read_csv("data/visual_train_labels.csv")
    face_df = df[df["face"].isin(["front", "back"])].copy()
    face_df["label"] = face_df["face"].map({"front": 0, "back": 1})

    random_path = Path("data/raw/not_medicine")
    random_files = list(random_path.glob("*.*")) if random_path.exists() else []
    random_df = pd.DataFrame(
        {"path": [str(p) for p in random_files], "label": [2] * len(random_files)}
    )

    final_df = pd.concat([face_df[["path", "label"]], random_df]).reset_index(drop=True)
    final_df = final_df[final_df["path"].apply(lambda x: Path(x).exists())].reset_index(
        drop=True
    )

    print(f"Total valid images for training: {len(final_df)}")

    # We add data augmentation to prevent memorization
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),  # Random crops
            transforms.RandomRotation(15),  # Random rotation
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    dataset = GatekeeperDataset(final_df, transform)
    # Train on everything
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = GatekeeperModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # Live graph setup
    plt.ion()
    fig, ax = plt.subplots()
    losses = []

    print(f"\nTraining on {device} (No validation split, 100% train data)...")
    epochs = 15
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        losses.append(avg_loss)
        print(f"Epoch {epoch + 1:02d}/{epochs} | Train Loss: {avg_loss:.4f}")

        # Update live graph
        ax.clear()
        ax.set_title("Gatekeeper Training (100% Data, Augmented)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--")
        ax.plot(losses, color="blue", marker="o")
        plt.pause(0.1)

    # Save the final model
    Path("results").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "results/gatekeeper.pth")
    print("\nSaved to results/gatekeeper.pth")
    plt.ioff()
    plt.show()
