from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch

from src.config import require_file
from src.vision_branch.weights import load_weights

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_MODELS: dict[str, torch.nn.Module] = {}


def load_model(
    path: str | Path,
    factory: Callable[[], torch.nn.Module],
    what: str,
    hint: str = "",
) -> torch.nn.Module:
    path = Path(path)
    key = f"{what}:{path.resolve()}"
    if key not in _MODELS:
        require_file(path, what, hint)
        _MODELS[key] = load_weights(factory(), path, device)
    return _MODELS[key]
