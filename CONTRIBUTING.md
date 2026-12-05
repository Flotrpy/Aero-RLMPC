# Contributing

Aero-RLMPC is a single-author research project. The sole author and maintainer is Affan Shaik, and the specification in [docs/SPECIFICATION.md](docs/SPECIFICATION.md) is frozen at v1.0, so feature pull requests are not being accepted. Bug reports and questions are welcome as issues. For a bug, please include the commit, the command you ran and the full error output.

Anything you send must keep the project's scope: an educational, non-operational simulation. See [SECURITY.md](SECURITY.md) for security reports.

## Setting up

Use Python 3.11 or 3.12. The full setup for Windows PowerShell, Linux and macOS is in the [README](README.md). In short:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

## Checks

Run these before every commit. CI runs the same commands on Ubuntu and Windows with Python 3.11 and 3.12.

```bash
ruff check .
ruff format --check .
PYTHONWARNDEFAULTENCODING=1 pytest -m "not slow" --cov=aero_rlmpc
```

An optional [pre-commit](https://pre-commit.com/) configuration runs the same Ruff checks on each commit (`pip install pre-commit`, then `pre-commit install`).

On Windows PowerShell set the variable first with `$env:PYTHONWARNDEFAULTENCODING = "1"`.

- Coverage of `aero_rlmpc` is kept at 100%, so new code needs tests.
- `PYTHONWARNDEFAULTENCODING=1` turns any text I/O without an explicit encoding into an error. Always pass `encoding="utf-8"` when reading or writing text.
- Warnings are errors in the test suite (`filterwarnings = error` in `pyproject.toml`). A new warning filter needs a comment explaining why.
- The long-running tests are marked `slow` and excluded from the default run. Run them with `pytest -m slow`; CI runs them from the manual `Slow tests` workflow.

## Conventions

- Commit subjects use conventional prefixes: `feat:`, `fix:`, `test:`, `docs:`, `ci:`, `build:`, `refactor:`, `chore:`. One logical change per commit, and a fix goes in with its test.
- Commits are authored as Affan Shaik (see section 14.3 of the specification for the Git identity). Commit messages and documentation do not name tools or assistants; `tests/unit/test_docs.py` scans the documentation for this.
- Results are never invented. A number appears in a document only after a completed, logged run produced it, and placeholders read `[pending: <experiment id>]`.
- Configuration is validated at the boundary: loaders reject unknown keys and wrong types with `ConfigError`, and command-line scripts report bad input through `parser.error`.
- Do not commit `results/raw/`, checkpoints or run directories (they are git-ignored). Only summary tables and figures are committed.

Releases follow [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md), and notable changes are recorded in [CHANGELOG.md](CHANGELOG.md).
