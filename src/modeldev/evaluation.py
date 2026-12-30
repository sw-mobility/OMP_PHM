"""Prediction and metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from .registry import Registry

METRICS = Registry("metric")


@METRICS.register("mse")
def mean_squared_error(predictions: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean((predictions - targets) ** 2))


@METRICS.register("mae")
def mean_absolute_error(predictions: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean(np.abs(predictions - targets)))


def predict(
    model: nn.Module,
    inputs: np.ndarray,
    device: str = "cpu",
    batch_size: int = 256,
) -> np.ndarray:
    """Run ``model`` over ``inputs`` in batches and return the outputs as one array."""
    model.eval()
    outputs = []
    with torch.inference_mode():
        for offset in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[offset : offset + batch_size]).to(device)
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs)


def evaluate(
    model: nn.Module,
    inputs: np.ndarray,
    targets: np.ndarray,
    metrics: Sequence[str] = ("mse", "mae"),
    device: str = "cpu",
) -> dict[str, float]:
    """Compute the named metrics of ``model`` on one split."""
    predictions = predict(model, inputs, device)
    return {name: METRICS.get(name)(predictions, targets) for name in metrics}
