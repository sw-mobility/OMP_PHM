"""Input transforms fitted on the training split and applied to every split."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .registry import Registry


class Transform(Protocol):
    def fit(self, inputs: np.ndarray) -> Transform: ...

    def apply(self, inputs: np.ndarray) -> np.ndarray: ...


TRANSFORMS = Registry("transform")


@TRANSFORMS.register("identity")
class Identity:
    def fit(self, inputs: np.ndarray) -> Identity:
        return self

    def apply(self, inputs: np.ndarray) -> np.ndarray:
        return inputs


@TRANSFORMS.register("standardize")
class Standardize:
    """Zero mean and unit variance per input element, estimated on the training split."""

    def fit(self, inputs: np.ndarray) -> Standardize:
        self.mean_ = inputs.mean(axis=0)
        self.scale_ = np.maximum(inputs.std(axis=0), 1e-8)
        return self

    def apply(self, inputs: np.ndarray) -> np.ndarray:
        return ((inputs - self.mean_) / self.scale_).astype(inputs.dtype)
