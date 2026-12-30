"""Random arrays, so the skeleton can be exercised without any real data."""

from __future__ import annotations

import math

import numpy as np

from ..settings import Settings
from . import SOURCES

_SPLITS = {"train": 0, "eval": 1}


@SOURCES.register("random")
class RandomSource:
    """Gaussian inputs and targets that are a fixed random mix of them plus noise."""

    def __init__(self, settings: Settings) -> None:
        data = settings.data
        self._input_shape = data.input_shape
        self._output_shape = data.output_shape
        self._counts = {"train": data.train_samples, "eval": data.eval_samples}
        self._seed = int(data.options.get("seed", 0))
        width_in, width_out = math.prod(self._input_shape), math.prod(self._output_shape)
        rng = np.random.default_rng(self._seed)
        self._mix = rng.normal(size=(width_in, width_out)) / math.sqrt(width_in)

    def load(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        if split not in _SPLITS:
            raise ValueError(f"unknown split '{split}'; expected one of {sorted(_SPLITS)}")
        count = self._counts[split]
        rng = np.random.default_rng([self._seed, _SPLITS[split]])
        inputs = rng.normal(size=(count, *self._input_shape))
        targets = inputs.reshape(count, -1) @ self._mix
        targets = targets + 0.05 * rng.normal(size=targets.shape)
        return (
            inputs.astype(np.float32),
            targets.reshape(count, *self._output_shape).astype(np.float32),
        )
