from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from modeldev.data import SOURCES, build_source
from modeldev.models import MODELS, build_model
from modeldev.registry import Registry
from modeldev.settings import Settings
from modeldev.stores import STORES
from modeldev.transforms import TRANSFORMS
from modeldev.workflow import run_evaluation, run_training


def make_settings(tmp_path: Path, **sections) -> Settings:
    raw = {
        "data": {"input_shape": [4, 3], "output_shape": [2], "train_samples": 256},
        "training": {"epochs": 20, "learning_rate": 0.01},
        "output": {"directory": str(tmp_path / "outputs")},
    }
    for name, values in sections.items():
        raw[name] = {**raw.get(name, {}), **values}
    return Settings.from_dict(raw, env={})


def test_registry_registers_builds_and_rejects_duplicates():
    registry = Registry("thing")
    registry.register("double")(lambda value: value * 2)

    assert registry.build("double", 4) == 8
    assert registry.names() == ("double",)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("double")(lambda value: value)
    with pytest.raises(ValueError, match="unknown thing"):
        registry.get("missing")


def test_only_local_components_are_shipped():
    assert SOURCES.names() == ("random",)
    assert STORES.names() == ("local",)
    assert MODELS.names() == ("placeholder",)


def test_random_source_is_deterministic_and_shaped(tmp_path):
    settings = make_settings(tmp_path)
    inputs, targets = build_source(settings).load("train")
    again, _ = build_source(settings).load("train")

    assert inputs.shape == (256, 4, 3) and targets.shape == (256, 2)
    assert inputs.dtype == targets.dtype == np.float32
    assert np.array_equal(inputs, again)
    with pytest.raises(ValueError, match="unknown split"):
        build_source(settings).load("holdout")


def test_placeholder_model_maps_input_shape_to_output_shape(tmp_path):
    for params in ({}, {"hidden_units": 16}):
        model = build_model(make_settings(tmp_path, model={"params": params}))
        assert model(torch.zeros(5, 4, 3)).shape == (5, 2)


def test_standardize_uses_training_statistics():
    inputs = np.array([[1.0, 10.0], [3.0, 30.0]], dtype=np.float32)
    transform = TRANSFORMS.build("standardize").fit(inputs)

    assert np.allclose(transform.apply(inputs), [[-1.0, -1.0], [1.0, 1.0]])
    assert TRANSFORMS.build("identity").fit(inputs).apply(inputs) is inputs


def test_training_reduces_loss_and_writes_outputs(tmp_path):
    settings = make_settings(tmp_path, data={"transform": "standardize"})
    summary = run_training(settings)

    assert summary["train_loss"][-1] < 0.5 * summary["train_loss"][0]
    assert len(summary["eval_loss"]) == 20
    assert set(summary["metrics"]) == {"mse", "mae"}

    outputs = Path(settings.output.directory)
    stored = json.loads((outputs / "training.json").read_text(encoding="utf-8"))
    assert stored["checkpoint"] == str(outputs / "model.pt")

    metrics = run_evaluation(settings, outputs / "model.pt")
    assert metrics == pytest.approx(summary["metrics"])
