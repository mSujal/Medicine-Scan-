from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from src.config import load_config, resolve_path
from src.vision_branch.gatekeeper import GatekeeperModel
from src.vision_branch.loading import device, load_model as load_cached_model
from src.vision_branch.transforms import image_to_tensor

LABELS = {0: "front", 1: "back", 2: "not_medicine"}
TRAIN_HINT = "Train it first: python -m scripts.train_gatekeeper"


def load_model(path: str | Path | None = None, cfg: dict | None = None) -> GatekeeperModel:
    if path is None:
        cfg = cfg if cfg is not None else load_config()
        path = resolve_path(cfg, "gatekeeper_model")
    return load_cached_model(path, lambda: GatekeeperModel(pretrained=False),
                             "Gatekeeper weights", TRAIN_HINT)


def classify_with_confidence(img: Image.Image,
                             model: GatekeeperModel | None = None) -> tuple[int, float]:
    model = model if model is not None else load_model()
    x = image_to_tensor(img, autocrop=False).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    label = int(torch.argmax(probs).item())
    return label, float(probs[label].item())


def classify_image_side(img: Image.Image) -> int:
    return classify_with_confidence(img)[0]
