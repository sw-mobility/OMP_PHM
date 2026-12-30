"""A plain supervised training loop."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .registry import Registry
from .settings import TrainingSettings

LOSSES = Registry("loss")
LOSSES.register("mse")(nn.MSELoss)
LOSSES.register("mae")(nn.L1Loss)

Arrays = tuple[np.ndarray, np.ndarray]


@dataclass
class History:
    """Mean loss per epoch."""

    train_loss: list[float] = field(default_factory=list)
    eval_loss: list[float] = field(default_factory=list)


class Trainer:
    def __init__(self, model: nn.Module, settings: TrainingSettings) -> None:
        self.model = model.to(settings.device)
        self.settings = settings
        self.loss_fn = LOSSES.build(settings.loss)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)

    def fit(self, train: Arrays, evaluation: Arrays | None = None) -> History:
        torch.manual_seed(self.settings.seed)
        train_loader = self._loader(train, shuffle=True)
        eval_loader = self._loader(evaluation, shuffle=False) if evaluation else None

        history = History()
        for _ in range(self.settings.epochs):
            history.train_loss.append(self._run_epoch(train_loader, update=True))
            if eval_loader is not None:
                history.eval_loss.append(self._run_epoch(eval_loader, update=False))
        self.model.eval()
        return history

    def _loader(self, arrays: Arrays, shuffle: bool) -> DataLoader:
        inputs, targets = arrays
        dataset = TensorDataset(torch.from_numpy(inputs), torch.from_numpy(targets))
        return DataLoader(dataset, batch_size=self.settings.batch_size, shuffle=shuffle)

    def _run_epoch(self, loader: DataLoader, update: bool) -> float:
        self.model.train(update)
        total, count = 0.0, 0
        with torch.set_grad_enabled(update):
            for inputs, targets in loader:
                inputs = inputs.to(self.settings.device)
                targets = targets.to(self.settings.device)
                loss = self.loss_fn(self.model(inputs), targets)
                if update:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                total += loss.item() * len(inputs)
                count += len(inputs)
        return total / max(count, 1)
