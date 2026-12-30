"""Command line entry point: ``modeldev``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def _train(args: argparse.Namespace) -> int:
    from .settings import Settings
    from .workflow import run_training

    summary = run_training(Settings.from_file(args.settings))
    print(f"model       {summary['model']}")
    print(f"train loss  {summary['train_loss'][0]:.4f} -> {summary['train_loss'][-1]:.4f}")
    for name, value in summary["metrics"].items():
        print(f"eval {name:<6} {value:.4f}")
    print(f"checkpoint  {summary['checkpoint']}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from .settings import Settings
    from .workflow import run_evaluation

    metrics = run_evaluation(Settings.from_file(args.settings), args.checkpoint)
    for name, value in metrics.items():
        print(f"eval {name:<6} {value:.4f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="modeldev", description="Model development skeleton.")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train a model and save a checkpoint")
    train.add_argument("--settings", required=True, help="path to the YAML settings file")
    train.set_defaults(func=_train)

    evaluate = commands.add_parser("evaluate", help="score a saved checkpoint")
    evaluate.add_argument("--settings", required=True, help="path to the YAML settings file")
    evaluate.add_argument("--checkpoint", required=True, help="path to the saved weights")
    evaluate.set_defaults(func=_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
