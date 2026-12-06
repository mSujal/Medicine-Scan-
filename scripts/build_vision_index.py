from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import load_config, resolve_path
from src.vision_branch.embedder import autocrop_enabled, get_embedding, load_model


def main() -> None:
    ap = argparse.ArgumentParser()
    cfg = load_config()
    ap.add_argument("--csv", default=str(resolve_path(cfg, "visual_labels")))
    ap.add_argument("--model", default=str(resolve_path(cfg, "siamese_model")))
    ap.add_argument("--out", default=str(resolve_path(cfg, "vision_embeddings")))
    ap.add_argument("--all-faces", action="store_true",
                    help="index every image, not only front faces")
    args = ap.parse_args()

    model = load_model(args.model)
    autocrop = autocrop_enabled(cfg)
    print(f"Building vision embeddings index (autocrop={autocrop})...")

    df = pd.read_csv(args.csv)
    df = df[df["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    all_classes = set(df["class_id"].astype(str))

    if "face" in df.columns and not args.all_faces:
        df = df[df["face"] == "front"].reset_index(drop=True)
        missing = sorted(all_classes - set(df["class_id"].astype(str)))
        if missing:
            print(f"WARNING: {len(missing)} classes have no front image and are NOT indexed: "
                  f"{', '.join(missing)}")

    embeddings: list[np.ndarray] = []
    class_ids: list[str] = []
    paths: list[str] = []
    for _, row in df.iterrows():
        try:
            img = Image.open(row["path"]).convert("RGB")
            embeddings.append(get_embedding(img, model=model, autocrop=autocrop))
            class_ids.append(str(row["class_id"]))
            paths.append(str(row["path"]))
        except Exception as e:
            print(f"Skipping {row['path']}: {e}")

    if not embeddings:
        raise SystemExit("No embeddings were produced; check the CSV paths.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, embeddings=np.stack(embeddings).astype(np.float32),
             strip_ids=np.array(class_ids), paths=np.array(paths))
    per_class = pd.Series(class_ids).value_counts()
    print(f"Saved {len(embeddings)} embeddings for {per_class.size} classes "
          f"(min {per_class.min()}, max {per_class.max()} per class) -> {out_path}")

if __name__ == "__main__":
    main()
