from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.vision_branch.embedder import get_embedding as embed_image
from src.vision_branch.embedder import load_model


def get_embedding(img_path, model):
    return embed_image(Image.open(img_path).convert("RGB"), model=model)


def main():
    model = load_model()
    print("Loading data for evaluation...")
    df = pd.read_csv("data/visual_train_labels.csv")
    valid_df = df[df["path"].apply(lambda x: Path(x).exists())]

    refs = valid_df[valid_df["role"] == "train_index"]
    queries = valid_df[valid_df["role"] == "query"]

    ref_embeddings = {}
    for class_id, group in refs.groupby("class_id"):
        class_embs = [get_embedding(row["path"], model) for _, row in group.iterrows()]

        avg_emb = np.mean(class_embs, axis=0)
        ref_embeddings[class_id] = avg_emb / np.linalg.norm(avg_emb)

    print(f"Loaded {len(ref_embeddings)} reference classes.")
    print(f"Testing on {len(queries)} total query images...\n")

    accuracies = []

    for run in range(1, 6):
        correct = 0
        total = 0

        query_sample = queries.sample(frac=1.0, random_state=42 + run).reset_index(
            drop=True
        )

        for _, row in query_sample.iterrows():
            query_class = row["class_id"]
            query_emb = get_embedding(row["path"], model)

            best_class = None
            best_score = -1.0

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

    print("\n--- FINAL RESULTS ---")
    print(f"Mean Accuracy: {np.mean(accuracies):.2f}%")
    print(f"Standard Deviation: {np.std(accuracies):.2f}%")
    print(
        "If the standard deviation is low, it means the 60% is a robust, reliable result, not luck."
    )


if __name__ == "__main__":
    main()
