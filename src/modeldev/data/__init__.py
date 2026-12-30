"""Data sources: where training and evaluation arrays come from."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..registry import Registry
from ..settings import Settings


class DataSource(Protocol):
    def load(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(inputs, targets)`` for the split ``"train"`` or ``"eval"``."""
        ...


SOURCES = Registry("data source")


def build_source(settings: Settings) -> DataSource:
    return SOURCES.build(settings.data.source, settings)


from . import random_source  # noqa: E402,F401  (registers the source)
