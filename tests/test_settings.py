from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from modeldev.settings import Settings, SettingsError, expand_env

EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "settings.example.yaml"

# Words that would mean connection details or secrets crept into the settings file.
FORBIDDEN = (
    "endpoint",
    "host",
    "url",
    "port",
    "account",
    "user",
    "password",
    "credential",
    "secret",
    "token",
    "key",
    "connection",
)


def _keys(node) -> set[str]:
    if isinstance(node, dict):
        return {str(key).lower() for key in node} | {k for v in node.values() for k in _keys(v)}
    if isinstance(node, list):
        return {k for item in node for k in _keys(item)}
    return set()


def test_expand_env_uses_value_then_default():
    env = {"RUN_DIR": "runs"}
    assert expand_env("${RUN_DIR}/${RUN_NAME:-first}", env) == "runs/first"
    assert expand_env({"a": ["${RUN_DIR}"]}, env) == {"a": ["runs"]}
    with pytest.raises(SettingsError, match="MISSING_NAME"):
        expand_env("${MISSING_NAME}", {})


def test_example_settings_load_without_any_environment():
    settings = Settings.from_file(EXAMPLE, env={})

    assert settings.data.source == "random"
    assert settings.data.input_shape == (8,)
    assert settings.model.name == "placeholder"
    assert settings.output.store == "local"


def test_example_settings_hold_run_parameters_only():
    raw = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))

    assert set(raw) == {"data", "model", "training", "output"}
    offending = {key for key in _keys(raw) if any(word in key for word in FORBIDDEN)}
    assert not offending


def test_invalid_settings_are_rejected():
    with pytest.raises(SettingsError, match="unknown section"):
        Settings.from_dict({"connections": {}}, env={})
    with pytest.raises(SettingsError, match="unknown key"):
        Settings.from_dict({"training": {"epoch": 3}}, env={})
    with pytest.raises(SettingsError, match="positive"):
        Settings.from_dict({"data": {"input_shape": [0]}}, env={})
