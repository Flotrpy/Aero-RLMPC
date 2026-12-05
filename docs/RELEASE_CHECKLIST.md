# Release checklist for v1.0.0

The code, tests, documentation and tooling are prepared for a release. What remains needs the experiment runs, which the author runs on their own computer. Do the steps in order and tick them off; no step may be skipped, and nothing is tagged until the last one.

Nothing here has been done yet. Until it is, the version stays `0.1.0`, no result is claimed anywhere, and every result in the paper and the documents reads `[pending]`.

## 1. Check the starting point

- [ ] `git status` is clean on `main` and the latest push has a green CI run on all four jobs (Ubuntu and Windows, Python 3.11 and 3.12).
- [ ] `ruff check .` and `ruff format --check .` pass.
- [ ] `PYTHONWARNDEFAULTENCODING=1 pytest -m "not slow" --cov=aero_rlmpc` passes with 100% coverage, and `pytest -m slow` passes (or run the `Slow tests` workflow from the Actions tab).

## 2. Run the experiments

Follow [RUNNING_EXPERIMENTS.md](RUNNING_EXPERIMENTS.md) exactly. Raw outputs stay in `results/raw/` (git-ignored).

- [ ] Re-measure throughput (`scripts/benchmark_throughput.py`) and record the rates in [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md).
- [ ] Dry-run the main plan and decide the budget (target or fallback). Record the decision and the reason in COMPUTE_BUDGET.md, and set `budget:` in `configs/experiments/main.yaml`.
- [ ] Run the pilot on validation seeds only (`configs/experiments/pilot.yaml`).
- [ ] Fill every `[pending: pilot]` entry in [FROZEN_CONFIG.md](FROZEN_CONFIG.md), update the YAML files to match, and commit before the main run. Set `analysis.non_inferiority` only with a written justification of the margin.
- [ ] Run the main experiment (`main.yaml`), the ablations (`ablations.yaml`) and the sensitivity analysis (`sensitivity.yaml`). Restart interrupted runs with the same command.
- [ ] Check every run's manifest and the experiment manifest: the steps and seeds actually completed must be the ones reported. Report failed or incomplete runs; do not drop them silently.

## 3. Analyze and commit the summaries

- [ ] Run `scripts/analyze_experiment.py` for each experiment (the run script does this in its analyze stage) and review `report.md`.
- [ ] Commit only the summaries in `results/summaries/<experiment>/` and the benchmark files in `results/benchmarks/`. Do not commit `results/raw/`, checkpoints or run directories.
- [ ] Generate the figures with `scripts/make_figures.py` (including the replayed trajectories and GIFs you want to show), and the static report with `scripts/make_report.py`. Commit them under `figures/<experiment>/`.
- [ ] Write `docs/RESULTS.md` (the statistical report required by section 14.1 of the specification) from the committed tables only. Report two levels of n separately: independent training seeds and evaluation episodes. Include null and negative results.
- [ ] Open the dashboard with `streamlit run dashboard/app.py` and check each page against the committed summaries.

## 4. Replace the placeholders

- [ ] Replace every `[pending]` and `[pending: <experiment id>]` marker in `paper/paper.md`, [FROZEN_CONFIG.md](FROZEN_CONFIG.md), [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md) and the other documents with values copied from the committed tables. Search with `grep -rn "pending" docs paper README.md`.
- [ ] Update `tests/unit/test_docs.py` where it asserts that results are placeholders (`test_results_tables_contain_only_placeholders`, `test_results_section_is_marked_pending`), so it checks the filled tables instead.
- [ ] Update the README status section and the commit tracker ([COMMIT_PROGRESS.md](COMMIT_PROGRESS.md)), and move the "Not yet done" entries of [CHANGELOG.md](../CHANGELOG.md) to the release section.
- [ ] Confirm that no document claims more than the data show, and that the educational, non-operational statement is still present in the README and the paper.

## 5. Bump the version

The version appears in three places and `tests/unit/test_package.py` and `tests/unit/test_docs.py` check that they agree.

- [ ] `pyproject.toml`: `version = "1.0.0"`.
- [ ] `aero_rlmpc/__init__.py`: `__version__ = "1.0.0"`.
- [ ] `CITATION.cff`: `version: 1.0.0` (and add `date-released` with the release date).
- [ ] `CHANGELOG.md`: rename `[Unreleased]` to `[1.0.0] - YYYY-MM-DD`, add a fresh empty `[Unreleased]` section and the comparison links at the bottom.
- [ ] Consider moving `Development Status` in `pyproject.toml` from `3 - Alpha` to `4 - Beta` or `5 - Production/Stable` if it fits.

## 6. Final verification

- [ ] Re-run the checks of step 1 on a clean clone with a fresh virtual environment, on Windows and on one other platform if available.
- [ ] Build the distributions (`python -m pip install build`, then `python -m build`) and check that the wheel imports (`python -c "import aero_rlmpc; print(aero_rlmpc.__version__)"`). The wheel contains only the package; the configs are read from a source checkout, so install the source distribution or the repository in editable mode to run the experiments.
- [ ] Push to `main` and wait for CI to be green on all four jobs.

## 7. Tag and publish

- [ ] `git tag -a v1.0.0 -m "v1.0.0"` on the commit that passed CI, then `git push origin v1.0.0`.
- [ ] Create the GitHub release from the tag with the changelog section as its notes. Small final models and summary CSVs may be attached ([SPECIFICATION.md](SPECIFICATION.md), section 7.3).
- [ ] Add the release tag and the commit SHA of the evaluated code to the reproducibility statement (section 11) of `paper/paper.md`.
