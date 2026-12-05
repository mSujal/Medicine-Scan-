from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from src.vision_branch.siamese import SiameseNetwork

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SiameseNetwork().to(device)
model.load_state_dict(torch.load("results/siamese_model.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def main() -> None:
    print("Building vision embeddings index...")
    df: pd.DataFrame = pd.read_csv("data/visual_train_labels.csv")

    valid_df: pd.DataFrame = df[df["path"].apply(lambda x: Path(x).exists())].reset_index(drop=True)
    reference_df: pd.DataFrame = valid_df.groupby("class_id").first().reset_index()

    embeddings: list[np.ndarray] = []
    class_ids: list[str] = []

    with torch.no_grad():
        for _, row in reference_df.iterrows():
            try:
                img = Image.open(row["path"]).convert("RGB")
                img_tensor: torch.Tensor = transform(img).unsqueeze(0).to(device)
                emb: torch.Tensor = model.forward_one(img_tensor)
                emb_np: np.ndarray = emb.cpu().numpy().flatten()
                embeddings.append(emb_np)
                class_ids.append(str(row["class_id"]))
                print(f"Processed: {row['class_id']}")
            except Exception as e:
                print(f"Skipping {row['path']}: {e}")

    Path("results").mkdir(exist_ok=True)
    out_path = "results/vision_embeddings.npz"
    np.savez(out_path, embeddings=np.array(embeddings), strip_ids=np.array(class_ids))
    print(f"Saved {len(embeddings)} embeddings → {out_path}")


if __name__ == "__main__":
    main()
