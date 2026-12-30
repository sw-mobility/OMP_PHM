"""Save and restore model weights."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def save_checkpoint(model: nn.Module, path: str | Path) -> Path:
    """Write the model's ``state_dict`` and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def load_checkpoint(model: nn.Module, path: str | Path, device: str = "cpu") -> nn.Module:
    """Load weights into ``model``. Only tensors are unpickled (``weights_only=True``)."""
    state = torch.load(Path(path), map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()
