# model-dev-template

[한국어](README.ko.md)

A small, vendor-neutral skeleton for developing machine-learning models. It
holds the plumbing most projects end up writing: one settings file, a
data-source interface, a model registry, a training loop, evaluation,
checkpoints and a result store.

```mermaid
flowchart LR
    S[Settings] --> D[Data source]
    S --> M[Model]
    D --> T[Transform]
    T --> TR[Trainer]
    M --> TR
    TR --> E[Evaluation]
    TR --> C[Checkpoint]
    E --> R[Result store]
```

## Scope

This is a template, not a finished application.

* It contains no data, no trained weights and no project-specific model. The
  only model is a placeholder, and the only working data source generates
  random arrays.
* It contains no connectors to external systems and no connection settings.
  Reading from a real data store or writing results elsewhere is left to the
  project that uses the template.

## Quick start

Python 3.10 or newer. Clone this repository and run the following from its root:

```bash
pip install -e ".[dev]"
modeldev train --settings configs/settings.example.yaml
```

```text
model       placeholder
train loss  0.6744 -> 0.4968
eval mse    0.4640
eval mae    0.5552
checkpoint  outputs/model.pt
```

Score the saved checkpoint again with:

```bash
modeldev evaluate --settings configs/settings.example.yaml --checkpoint outputs/model.pt
```

## Layout

```text
├── configs/settings.example.yaml   example settings (placeholders only)
├── src/modeldev/
│   ├── settings.py                 typed settings, ${ENV} expansion
│   ├── registry.py                 name -> component lookup
│   ├── data/                       DataSource interface, random source
│   ├── transforms.py               input transforms
│   ├── models/                     model registry, placeholder model
│   ├── trainer.py                  training loop
│   ├── evaluation.py               prediction and metrics
│   ├── checkpoints.py              save and load weights
│   ├── stores.py                   result store (local files)
│   ├── workflow.py                 train and evaluate, end to end
│   └── cli.py                      the modeldev command
└── tests/
```

## Settings

Copy `configs/settings.example.yaml` to `configs/settings.yaml` (git-ignored).

| Section | Purpose |
| --- | --- |
| `data` | data source, sample shapes, transform |
| `model` | registered model name and its constructor parameters |
| `training` | epochs, batch size, learning rate, loss, seed, device |
| `output` | output directory, result store, metrics |

The file holds run parameters only. Any string may contain `${NAME}` or
`${NAME:-default}`, replaced from the environment when the file is loaded.

## Extending

Every component is looked up by the name used in the settings file.

```python
from torch import nn
from modeldev.models import MODELS


@MODELS.register("my-model")
class MyModel(nn.Module):
    def __init__(self, input_shape, output_shape, **params): ...
    def forward(self, inputs): ...
```

| To add | Register in | Interface |
| --- | --- | --- |
| a model | `modeldev.models.MODELS` | `nn.Module(input_shape, output_shape, **params)` |
| a data source | `modeldev.data.SOURCES` | `load(split) -> (inputs, targets)` |
| a transform | `modeldev.transforms.TRANSFORMS` | `fit(inputs)`, `apply(inputs)` |
| a loss | `modeldev.trainer.LOSSES` | a `torch` loss module |
| a metric | `modeldev.evaluation.METRICS` | `metric(predictions, targets) -> float` |
| a result store | `modeldev.stores.STORES` | `save(name, record)` |

Import the module that registers your component before building it, for
example from `modeldev/models/__init__.py`.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format .
```

## Security

See [SECURITY.md](SECURITY.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).

## Acknowledgement

This work was supported by the Institute of Information & Communications
Technology Planning & Evaluation (IITP) grant funded by the Korea government
(MSIT) (No. RS-2024-00397615).
