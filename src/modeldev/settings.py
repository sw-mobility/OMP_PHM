"""Run parameters are read from one YAML settings file.

``${NAME}`` and ``${NAME:-default}`` in any string are replaced from the
environment when the file is loaded.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class SettingsError(ValueError):
    """The settings are missing a value or hold an invalid one."""


def expand_env(value: Any, env: Mapping[str, str]) -> Any:
    """Replace ``${NAME}`` and ``${NAME:-default}`` in every string of a nested structure."""
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            if name in env:
                return env[name]
            if default is not None:
                return default
            raise SettingsError(f"environment variable {name} is not set")

        return _ENV.sub(replace, value)
    if isinstance(value, Mapping):
        return {key: expand_env(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env(item, env) for item in value]
    return value


def _set(instance: Any, name: str, value: Any) -> None:
    object.__setattr__(instance, name, value)


@dataclass(frozen=True)
class DataSettings:
    source: str = "random"
    input_shape: tuple[int, ...] = (8,)
    output_shape: tuple[int, ...] = (1,)
    train_samples: int = 512
    eval_samples: int = 128
    transform: str = "identity"
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _set(self, "input_shape", tuple(int(size) for size in self.input_shape))
        _set(self, "output_shape", tuple(int(size) for size in self.output_shape))
        _set(self, "train_samples", int(self.train_samples))
        _set(self, "eval_samples", int(self.eval_samples))
        _set(self, "options", dict(self.options or {}))
        if not self.input_shape or not self.output_shape:
            raise SettingsError("[data] input_shape and output_shape must not be empty")
        if min(*self.input_shape, *self.output_shape, self.train_samples, self.eval_samples) <= 0:
            raise SettingsError("[data] shapes and sample counts must be positive")


@dataclass(frozen=True)
class ModelSettings:
    name: str = "placeholder"
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _set(self, "params", dict(self.params or {}))


@dataclass(frozen=True)
class TrainingSettings:
    epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 1e-3
    loss: str = "mse"
    seed: int = 0
    device: str = "cpu"

    def __post_init__(self) -> None:
        _set(self, "epochs", int(self.epochs))
        _set(self, "batch_size", int(self.batch_size))
        _set(self, "learning_rate", float(self.learning_rate))
        _set(self, "seed", int(self.seed))
        if self.epochs <= 0 or self.batch_size <= 0 or self.learning_rate <= 0:
            raise SettingsError("[training] epochs, batch_size, learning_rate must be positive")


@dataclass(frozen=True)
class OutputSettings:
    directory: str = "outputs"
    store: str = "local"
    metrics: tuple[str, ...] = ("mse", "mae")

    def __post_init__(self) -> None:
        _set(self, "metrics", tuple(str(name) for name in self.metrics))


_SECTIONS: dict[str, type] = {
    "data": DataSettings,
    "model": ModelSettings,
    "training": TrainingSettings,
    "output": OutputSettings,
}


def _build(section: str, cls: type, data: Any) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise SettingsError(f"[{section}] must be a mapping")
    unknown = set(data) - {item.name for item in fields(cls)}
    if unknown:
        raise SettingsError(f"[{section}] unknown key(s): {sorted(unknown)}")
    try:
        return cls(**data)
    except SettingsError:
        raise
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"[{section}] {exc}") from exc


@dataclass(frozen=True)
class Settings:
    data: DataSettings
    model: ModelSettings
    training: TrainingSettings
    output: OutputSettings

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], env: Mapping[str, str] | None = None) -> Settings:
        if not isinstance(raw, Mapping):
            raise SettingsError("the settings must be a mapping of sections")
        unknown = set(raw) - set(_SECTIONS)
        if unknown:
            raise SettingsError(f"unknown section(s): {sorted(unknown)}")
        expanded = expand_env(dict(raw), os.environ if env is None else env)
        return cls(
            **{name: _build(name, kind, expanded.get(name)) for name, kind in _SECTIONS.items()}
        )

    @classmethod
    def from_yaml(cls, text: str, env: Mapping[str, str] | None = None) -> Settings:
        return cls.from_dict(yaml.safe_load(text) or {}, env)

    @classmethod
    def from_file(cls, path: str | Path, env: Mapping[str, str] | None = None) -> Settings:
        return cls.from_yaml(Path(path).read_text(encoding="utf-8"), env)
