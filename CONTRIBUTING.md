# Contributing

Bug reports, questions and pull requests are welcome. The repository-wide
workflow (issues, branches, pull requests) is described in
[contribution.md](contribution.md). This page adds what is specific to the
code.

## Getting set up

From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Making a change

1. Open an issue first for anything larger than a small fix, so the approach
   can be agreed before you spend time on it.
2. Work on a branch, never directly on `main`.
3. Add or update tests. Tests must run without network access or credentials.
4. Run `ruff check .`, `ruff format .` and `pytest`.
5. Open a pull request that says what changed and why.

## What must not be committed

* Passwords, access keys, tokens, connection strings, or host names of real
  environments.
* Recorded data, trained weights, or names that identify a real system,
  customer or deployment.

If you are unsure whether something is safe to publish, leave it out and ask in
the pull request.

## Style

* Python 3.10+, formatted and linted with ruff (configuration in
  `pyproject.toml`).
* New components are registered by name and selected in the settings file.
* Public functions get a short docstring that says what they return.

For security problems see [SECURITY.md](SECURITY.md).
