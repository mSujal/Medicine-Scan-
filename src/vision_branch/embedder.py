from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config import load_config, resolve_path
from src.vision_branch.loading import device, load_model as load_cached_model
from src.vision_branch.siamese import SiameseNetwork
from src.vision_branch.transforms import image_to_tensor

TRAIN_HINT = ("Train it first: python -m scripts.train_siamese --full "
              "--out results/siamese_model.pth")


def autocrop_enabled(cfg: dict | None = None) -> bool:
    cfg = cfg if cfg is not None else load_config()
    return bool(((cfg or {}).get("vision") or {}).get("autocrop", False))


def load_model(path: str | Path | None = None, cfg: dict | None = None) -> SiameseNetwork:
    if path is None:
        cfg = cfg if cfg is not None else load_config()
        path = resolve_path(cfg, "siamese_model")
    return load_cached_model(path, lambda: SiameseNetwork(pretrained=False),
                             "Siamese weights", TRAIN_HINT)


def get_embedding(img: Image.Image, model: SiameseNetwork | None = None,
                  autocrop: bool | None = None) -> np.ndarray:
    model = model if model is not None else load_model()
    if autocrop is None:
        autocrop = autocrop_enabled()
    x = image_to_tensor(img, autocrop=autocrop).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model.forward_one(x)
    emb_np = emb.cpu().numpy().flatten().astype(np.float32)
    norm = float(np.linalg.norm(emb_np))
    return emb_np / norm if norm > 0 else emb_np
