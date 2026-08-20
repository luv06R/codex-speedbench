# Contributing

Contributions to codex-speedbench are welcome. Keep changes small, auditable,
and reproducible.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev,all]"
```

The `all` extra installs the optional Codex SDK and Responses dependencies. Use
only `.[dev]` when those backends are not needed.

## Checks

Run these before opening a pull request:

```bash
python -m unittest discover -s tests -v
ruff check src tests
python -m compileall -q src tests
```

Tests must not make live API or Codex calls. Use fakes or recorded event-shaped
objects so the suite remains deterministic and free to run.

## Pull requests

- Explain the user-visible behavior being changed.
- Add the smallest test that would fail without a non-trivial code change.
- Preserve backward-compatible output fields unless the change is explicitly
  documented as breaking.
- Do not commit benchmark runs, credentials, telemetry, caches, or generated
  reports.
- Update `README.md` when commands, metrics, output fields, or requirements
  change.

By contributing, you agree that your contribution is licensed under the MIT
License in this repository.
