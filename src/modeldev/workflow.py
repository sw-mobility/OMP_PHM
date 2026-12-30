"""The development loop in one place: data, model, training, evaluation, outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .checkpoints import load_checkpoint, save_checkpoint
from .data import build_source
from .evaluation import evaluate
from .models import build_model
from .settings import Settings
from .stores import build_store
from .trainer import Trainer
from .transforms import TRANSFORMS

CHECKPOINT_NAME = "model.pt"


def _prepared_splits(settings: Settings):
    source = build_source(settings)
    train_inputs, train_targets = source.load("train")
    eval_inputs, eval_targets = source.load("eval")
    transform = TRANSFORMS.build(settings.data.transform).fit(train_inputs)
    return (
        (transform.apply(train_inputs), train_targets),
        (transform.apply(eval_inputs), eval_targets),
    )


def run_training(settings: Settings) -> dict[str, Any]:
    """Train a model as described by ``settings`` and return a summary of the run."""
    train, evaluation = _prepared_splits(settings)
    torch.manual_seed(settings.training.seed)  # same initial weights on every run
    model = build_model(settings)
    history = Trainer(model, settings.training).fit(train, evaluation)

    checkpoint = save_checkpoint(model, Path(settings.output.directory) / CHECKPOINT_NAME)
    summary = {
        "model": settings.model.name,
        "epochs": settings.training.epochs,
        "train_loss": history.train_loss,
        "eval_loss": history.eval_loss,
        "metrics": evaluate(
            model, *evaluation, metrics=settings.output.metrics, device=settings.training.device
        ),
        "checkpoint": str(checkpoint),
    }
    build_store(settings).save("training", summary)
    return summary


def run_evaluation(settings: Settings, checkpoint: str | Path) -> dict[str, float]:
    """Score a saved checkpoint on the evaluation split."""
    _, evaluation = _prepared_splits(settings)
    model = load_checkpoint(build_model(settings), checkpoint, settings.training.device)
    metrics = evaluate(
        model, *evaluation, metrics=settings.output.metrics, device=settings.training.device
    )
    build_store(settings).save("evaluation", {"checkpoint": str(checkpoint), "metrics": metrics})
    return metrics
