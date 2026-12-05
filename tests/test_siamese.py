import random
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

transform = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def get_embedding(img_path):
    img = Image.open(img_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model.forward_one(img_tensor)
    return emb.cpu().numpy().flatten()


def main():
    print("Loading data for evaluation...")
    df = pd.read_csv("data/visual_train_labels.csv")
    valid_df = df[df["path"].apply(lambda x: Path(x).exists())]

    # Get ALL reference images and ALL query images
    refs = valid_df[valid_df["role"] == "train_index"]
    queries = valid_df[valid_df["role"] == "query"]

    # Build reference dictionary (Average embedding per class)
    ref_embeddings = {}
    for class_id, group in refs.groupby("class_id"):
        class_embs = [get_embedding(row["path"]) for _, row in group.iterrows()]
        # Average them and normalize
        avg_emb = np.mean(class_embs, axis=0)
        ref_embeddings[class_id] = avg_emb / np.linalg.norm(avg_emb)

    print(f"Loaded {len(ref_embeddings)} reference classes.")
    print(f"Testing on {len(queries)} total query images...\n")

    # Run the test 5 times with different random shuffles of the queries
    accuracies = []

    for run in range(1, 6):
        correct = 0
        total = 0

        # Shuffle the query dataframe using a different seed each run
        query_sample = queries.sample(frac=1.0, random_state=42 + run).reset_index(
            drop=True
        )

        for _, row in query_sample.iterrows():
            query_class = row["class_id"]
            query_emb = get_embedding(row["path"])

            best_class = None
            best_score = -1.0

            # Compare against all averages
            for ref_class, ref_emb in ref_embeddings.items():
                sim = np.dot(query_emb, ref_emb)
                if sim > best_score:
                    best_score = sim
                    best_class = ref_class

            if best_class == query_class:
                correct += 1
            total += 1

        acc = (correct / total) * 100
        accuracies.append(acc)
        print(f"Run {run}: Top-1 Accuracy = {acc:.2f}% ({correct}/{total})")

    print(f"\n--- FINAL RESULTS ---")
    print(f"Mean Accuracy: {np.mean(accuracies):.2f}%")
    print(f"Standard Deviation: {np.std(accuracies):.2f}%")
    print(
        "If the standard deviation is low, it means the 60% is a robust, reliable result, not luck."
    )


if __name__ == "__main__":
    main()
