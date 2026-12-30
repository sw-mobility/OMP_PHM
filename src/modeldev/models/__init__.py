"""Models, looked up by the name given in ``model.name``.

A model is a ``torch.nn.Module`` whose constructor accepts ``input_shape`` and
``output_shape`` (without the batch dimension) plus the entries of
``model.params``. Add your own in a new module and register it:

    @MODELS.register("my-model")
    class MyModel(nn.Module): ...
"""

from __future__ import annotations

from torch import nn

from ..registry import Registry
from ..settings import Settings

MODELS = Registry("model")


def build_model(settings: Settings) -> nn.Module:
    return MODELS.build(
        settings.model.name,
        input_shape=settings.data.input_shape,
        output_shape=settings.data.output_shape,
        **settings.model.params,
    )


from . import placeholder  # noqa: E402,F401  (registers the placeholder model)
