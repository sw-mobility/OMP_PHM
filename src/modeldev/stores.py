"""Result stores: where a run's summary is written."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from .registry import Registry
from .settings import Settings


class ResultStore(Protocol):
    def save(self, name: str, record: Mapping[str, Any]) -> None: ...


STORES = Registry("result store")


def build_store(settings: Settings) -> ResultStore:
    return STORES.build(settings.output.store, settings)


@STORES.register("local")
class LocalStore:
    """Writes each record as a JSON file in the output directory."""

    def __init__(self, settings: Settings) -> None:
        self.directory = Path(settings.output.directory)

    def save(self, name: str, record: Mapping[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{name}.json"
        path.write_text(json.dumps(dict(record), indent=2), encoding="utf-8")
