from __future__ import annotations

from pathlib import Path

import torch


def load_weights(model: torch.nn.Module, path: str | Path, device: torch.device,
                 train_hint: str = "") -> torch.nn.Module:
    path = Path(path)
    if not path.is_file():
        msg = f"Model weights not found: {path}"
        if train_hint:
            msg += f"\n{train_hint}"
        raise FileNotFoundError(msg)
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval()
