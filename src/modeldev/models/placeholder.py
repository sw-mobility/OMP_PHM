"""A stand-in network. Replace it with a real architecture."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from . import MODELS


@MODELS.register("placeholder")
class PlaceholderModel(nn.Module):
    """Flattens the input and applies one or two linear layers."""

    def __init__(
        self,
        input_shape: Sequence[int],
        output_shape: Sequence[int],
        hidden_units: int = 0,
    ) -> None:
        super().__init__()
        width_in, width_out = math.prod(input_shape), math.prod(output_shape)
        self._output_shape = tuple(output_shape)
        layers: list[nn.Module] = [nn.Flatten()]
        if hidden_units:
            layers += [nn.Linear(width_in, hidden_units), nn.ReLU()]
            width_in = hidden_units
        layers.append(nn.Linear(width_in, width_out))
        self.net = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs).reshape(inputs.shape[0], *self._output_shape)
