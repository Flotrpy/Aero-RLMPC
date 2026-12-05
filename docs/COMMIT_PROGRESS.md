# Commit Progress

Tracker for the project-wide commit target described in section 16 of [SPECIFICATION.md](SPECIFICATION.md).

| Item | Value |
|---|---|
| Project-wide target | 300 meaningful commits |
| Total meaningful commits completed | 126 |
| Latest completed milestone | M13, Hardening and release preparation. The v1.0.0 tag waits for the experiment results. M10 experiment tooling is complete; the experiment runs themselves are pending on the author's computer |
| Date of latest recorded milestone (EST) | 2026-12-05 |

## Commits per milestone

Planned counts are estimates from section 14.2 of the specification, not quotas.

| Milestone | Name | Planned (estimate) | Completed |
|---|---|---|---|
| M0 | Foundation | 14 | 10 |
| M1 | Atmosphere | 20 | 6 |
| M2 | Dynamics | 20 | 7 |
| M3 | Environment | 24 | 8 |
| M4 | Disturbances and uncertainty | 20 | 12 |
| M5 | Baseline (C1) | 12 | 6 |
| M6 | MPC-inspired (C2) | 32 | 8 |
| M7 | Standalone PPO (C3) | 24 | 9 |
| M8 | Hybrid (C4) | 24 | 8 |
| M9 | Evaluation and statistics | 28 | 10 |
| M10 | Experiments | 24 | 9 |
| M11 | Visualization and dashboard | 24 | 8 |
| M12 | Documentation and paper | 20 | 8 |
| M13 | Hardening and release | 14 | 17 |
| | **Total** | **300** | **126** |

## M0 commits

1. `docs: add draft technical specification (sections 1-16)`
2. `docs: freeze specification v1.0 with final statistical corrections`
3. `chore: add MIT license and gitignore`
4. `build: add project metadata, dependency ranges and tool configuration`
5. `feat: add YAML configuration loader with overrides and hashing`
6. `feat: add reproducible named-stream seed utilities`
7. `feat: add disjoint seed-split configuration and loader`
8. `test: add package version and public API tests`
9. `ci: add GitHub Actions workflow for Windows and Linux on Python 3.11 and 3.12`
10. `docs: add README setup instructions and commit progress tracker`

M0 finished with 10 commits against an estimate of 14. Estimates are not quotas, and no work was split to reach them.

## M1 commits

1. `feat: add normalized exponential density profile`
2. `feat: add Gaussian anomaly layers to density profile`
3. `feat: add analytic density gradient`
4. `feat: add relative-range atmosphere parameter sampling`
5. `feat: add atmosphere presets and YAML config builders`
6. `docs: document atmosphere milestone in README and commit tracker`

M1 finished with 6 commits against an estimate of 20. Estimates are not quotas, and no work was split to reach them.

## M2 commits

1. `refactor: share config validation helpers`
2. `feat: add normalized vehicle parameters and YAML config`
3. `feat: add 2D rigid-body descent dynamics with quadratic drag`
4. `feat: add zero-order-hold RK4 integration`
5. `feat: add analytic continuous-time Jacobians`
6. `feat: add ZOH discrete affine linearization`
7. `docs: document dynamics milestone and record autonomous workflow`

## M3 commits

1. `feat: add environment configuration and default YAML`
2. `feat: add Gaussian sensor noise model`
3. `feat: add seeded scenarios with split-to-preset mapping`
4. `feat: add Gymnasium descent environment core loop and spaces`
5. `feat: add terminal outcomes with touchdown interpolation`
6. `feat: add shaped descent reward`
7. `feat: register descent environment with Gymnasium`
8. `docs: document environment milestone in README and tracker`

## M4 commits

1. `feat: add power-law wind shear`
2. `feat: add Ornstein-Uhlenbeck turbulence process`
3. `feat: add 1-cosine discrete gust model`
4. `feat: add zero-order-hold wind model`
5. `feat: add wind levels, split mapping and seeded sampling`
6. `feat: add vehicle parameter randomization presets`
7. `feat: add optional first-order actuator lag`
8. `feat: sample wind level and vehicle parameters in scenarios`
9. `feat: wire wind and parameter randomization into environment splits`
10. `docs: document disturbance milestone in README and tracker`
11. `fix: read and write test files with explicit UTF-8 encoding`
12. `ci: fail tests on implicit default text encoding`

## M5 commits

1. `feat: add common controller interface`
2. `feat: add cascaded PD/PID baseline controller`
3. `feat: add episode rollout utilities`
4. `feat: add baseline gain grid search and tuning script`
5. `feat: freeze tuned baseline gains with provenance`
6. `docs: document baseline milestone in README and tracker`

## M6 commits

1. `feat: add MPC configuration and horizon reference generation`
2. `feat: add DARE terminal cost at nominal hover`
3. `feat: add DPP-compliant linearized MPC quadratic program`
4. `feat: add MPC-inspired controller with fallback chain`
5. `feat: add MPC weight candidate comparison and tuning script`
6. `feat: freeze sanity-tuned MPC weights with provenance`
7. `feat: add MPC timing benchmark script and recorded results`
8. `docs: document MPC milestone and altitude-floor decision`

## M7 commits

1. `feat: add PPO training configuration`
2. `feat: add training environments with action rescaling and seeds`
3. `feat: add run manifest with provenance metadata`
4. `feat: add checkpoint and validation callbacks`
5. `feat: add resumable PPO training entry point`
6. `feat: add standalone PPO controller`
7. `feat: add training CLI script`
8. `feat: add throughput benchmark and runtime estimate`
9. `docs: document PPO milestone in README and tracker`

## M8 commits

1. `feat: add bounded residual combination and residual observation`
2. `feat: feed back applied action to the MPC-inspired controller`
3. `feat: add residual action wrapper around the MPC controller`
4. `feat: add hybrid training configuration with zero-initialized residual`
5. `feat: train and resume hybrid residual PPO runs`
6. `feat: add hybrid MPC plus residual PPO controller`
7. `feat: add hybrid throughput benchmark`
8. `docs: document hybrid milestone in README and tracker`

## M9 commits

1. `feat: add per-episode evaluation metrics`
2. `feat: add paired evaluation runner with common random numbers`
3. `feat: add descriptive statistics and Wilson intervals`
4. `feat: add McNemar and estimand-driven paired tests`
5. `feat: add hierarchy-aware bootstrap and seed-level comparisons`
6. `feat: add non-inferiority test and Holm correction`
7. `feat: add threshold sensitivity re-scoring`
8. `feat: add evaluation CLI script`
9. `fix: ignore PyTorch inductor encoding warning on Windows`
10. `docs: document evaluation milestone in README and tracker`

## M10 commits (tooling)

1. `feat: add paired t-test and trimmed-mean sensitivity analyses`
2. `feat: add learning-curve efficiency metrics`
3. `feat: add ablation and evaluation-time override options`
4. `feat: add experiment configurations and strict loader`
5. `feat: add resumable experiment orchestration with dry-run estimates`
6. `fix: tolerate identical seed groups in Welch's test`
7. `feat: add experiment analysis tables and report generator`
8. `docs: add compute budget, frozen config, methodology and run guide`
9. `docs: record M10 tooling progress in commit tracker`

## M11 commits

1. `feat: add summary-table figure functions`
2. `feat: add trajectory plots and episode animation`
3. `feat: add dashboard data layer and shared figure set`
4. `feat: add figure generation script`
5. `feat: add local Streamlit results dashboard`
6. `feat: add static HTML report fallback`
7. `docs: document dashboard and figure workflow`
8. `docs: record M11 progress in commit tracker`

## M12 commits

1. `docs: add verified reference audit and bibliography`
2. `docs: add architecture guide`
3. `docs: add reproducibility guide`
4. `docs: add paper draft with pending results`
5. `docs: add citation metadata`
6. `test: check documentation links, citations and attribution`
7. `docs: document M12 in README`
8. `docs: record reference audit decision and M12 progress`

## M13 commits

1. `fix: validate the last seed of seed ranges and seed splits`
2. `fix: reject trajectory file seeds that discovery cannot find again`
3. `fix: compute difference shape coefficients on rescaled values`
4. `test: add property-based tests for statistics and learning curves`
5. `test: add property-based tests for seed-split disjointness`
6. `test: add property-based tests for action clipping and controller outputs`
7. `test: add end-to-end pipeline smoke test`
8. `test: add golden-metric regression for fixed-seed C1 and C2 rollouts`
9. `ci: add manual and weekly slow-test workflow and a job timeout`
10. `chore: add optional local Ruff pre-commit hooks`
11. `docs: add changelog`
12. `docs: add release checklist for v1.0.0`
13. `docs: add security policy and contributing guide`
14. `build: add project URLs, keywords and a source distribution manifest`
15. `test: scan root documents and check the changelog and release checklist`
16. `docs: document M13 hardening and the release path in README`
17. `docs: record M13 progress in commit tracker`

## CI status

- M0 (`80950d5`), M1 (`172a735`) and M2 (`1a9162e`): GitHub Actions passed on all four jobs (Ubuntu and Windows, Python 3.11 and 3.12).
- M3 (`9b35ad4`): failed on the two Windows jobs. Two tests read YAML files with the platform default encoding (cp1252 on Windows) and misread the `§` character. Fixed in `fix: read and write test files with explicit UTF-8 encoding`, and CI now sets `PYTHONWARNDEFAULTENCODING=1` so any implicit encoding fails on every platform.
- `cbb3ba6` (encoding fix), M5 (`048a05a`), M6 (`7db2d63`): passed on all four jobs.
- M9 (`b51a612`): passed on all four jobs.
- M7 (`ede0511`) and M8 (`71c57cf`): failed on the two Windows jobs. On Windows, PyTorch's `torch._inductor.cpp_builder` calls `locale.getpreferredencoding()` at import, which raises an EncodingWarning under `PYTHONWARNDEFAULTENCODING=1`. Fixed with a warning filter scoped to that module in `fix: ignore PyTorch inductor encoding warning on Windows`.
- M10 tooling (`235a76c`): passed on all four jobs.
- M11 (`6bb84dc`) and M12 (`d989afc`): passed on all four jobs.
- Later pushes are checked when GitHub reports their runs.

## Remaining work

- M10 runs (author's computer, see `docs/RUNNING_EXPERIMENTS.md`): re-measure throughput, decide the budget, run the pilot on validation seeds, fill `docs/FROZEN_CONFIG.md`, then run the main experiment, ablations and sensitivity analysis, and commit only the summaries.
- M10 pilot questions already recorded: C1 re-tuning with disturbances on, and PPO stability settings (validation seeds only).
- M11 figures and the dashboard are generated from committed summaries once the experiment runs exist.
- Paper results remain `[pending]` until the experiment runs finish.
- Release: follow `docs/RELEASE_CHECKLIST.md` after the experiment runs (commit summaries and figures, fill the paper's `[pending]` values, bump the version, tag v1.0.0).

## Counting rules

- Only meaningful commits on `main` count.
- Empty, duplicate and artificial commits are never counted or created.
- Counts are updated in the commit that completes or advances a milestone.
