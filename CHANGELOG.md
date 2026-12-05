# Changelog

All notable changes to this project are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project is intended to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once a release is tagged.

The experiment runs (M10) have not been executed yet, so nothing below reports a result, and the version is still `0.1.0`. The release steps are in [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md).

## [Unreleased]

Milestones M0 to M12 are complete and M13 (hardening and release preparation) is done except for the steps that need the experiment runs. Per-milestone commit lists are in [docs/COMMIT_PROGRESS.md](docs/COMMIT_PROGRESS.md).

### Added

- **M0, foundation.** Frozen specification v1.0, MIT license, packaging and dependency ranges, YAML configuration loader with overrides and hashing, named-stream seed utilities, disjoint seed splits, and a GitHub Actions workflow on Ubuntu and Windows with Python 3.11 and 3.12.
- **M1, atmosphere.** Normalized exponential density with Gaussian anomaly layers, its analytic gradient, relative-range parameter sampling and atmosphere presets.
- **M2, dynamics.** Normalized vehicle parameters, 2D rigid-body descent dynamics with quadratic drag, zero-order-hold RK4 integration, analytic Jacobians and exact ZOH discrete affine linearization.
- **M3, environment.** Gymnasium environment `AeroRLMPC/Descent-v0` with seeded scenarios, sensor noise, terminal outcomes with touchdown interpolation and a shaped reward.
- **M4, disturbances and uncertainty.** Power-law shear, Ornstein-Uhlenbeck turbulence, 1-cosine gusts, wind levels, vehicle-parameter randomization per split, optional actuator lag, and identical disturbance realizations for every controller at a given episode seed.
- **M5, baseline controller C1.** Common controller interface, cascaded PD/PID with gravity feedforward, episode rollouts, and gains frozen by a documented grid search on calm validation seeds.
- **M6, MPC-inspired controller C2.** DPP-compliant linearized quadratic program (CVXPY with Clarabel), DARE terminal cost, soft tilt and altitude limits, a shifted-plan then baseline fallback chain, sanity-tuned weights and a recorded timing benchmark.
- **M7, standalone PPO controller C3.** Stable-Baselines3 PPO with action rescaling, observation normalization, training seeds disjoint from every evaluation split, checkpoints, run manifests, resumable training, a training script and a throughput benchmark.
- **M8, hybrid controller C4.** Bounded, zero-initialized residual PPO correction on top of the MPC-inspired action, applied-action feedback to the MPC, hybrid training and resumption, and a hybrid throughput benchmark.
- **M9, evaluation and statistics.** Per-episode metrics, a paired evaluation runner with common random numbers, Wilson intervals, McNemar, estimand-driven paired tests with documented zero handling, hierarchy-aware bootstrap, seed-level comparisons, a Tango score non-inferiority test that requires an explicit margin, Holm correction, threshold sensitivity re-scoring and an evaluation script.
- **M10, experiment tooling.** Experiment configurations with a strict loader, resumable orchestration with dry-run runtime estimates, ablation and evaluation-time overrides, analysis tables and report generation, plus the compute budget, frozen configuration, methodology and run guides. The runs themselves are pending.
- **M11, visualization and dashboard.** Summary-table figures, trajectory plots and GIF replays, a local Streamlit dashboard and a static HTML report, built only from committed summary tables and shown with a clear message while none exist.
- **M12, documentation and paper.** Reference audit and verified bibliography, architecture and reproducibility guides, a paper draft whose results are all marked pending, citation metadata and documentation tests.
- **M13, hardening and release preparation.**
  - Property-based tests (Hypothesis) for the statistics functions, learning-curve summaries, seed-split disjointness, action clipping and controller outputs.
  - An end-to-end smoke test that runs the environment, C1 and C2 evaluation, analysis, figure and report generation into a temporary directory.
  - Golden-metric regression tests for fixed-seed C1 and C2 rollouts (`tests/regression/`).
  - `SECURITY.md`, `CONTRIBUTING.md`, this changelog, `docs/RELEASE_CHECKLIST.md`, a `MANIFEST.in` for the source distribution and project URLs and keywords in the package metadata.
  - A manual and weekly `Slow tests` workflow, a job timeout in the CI workflow and an optional local pre-commit configuration for Ruff.

### Fixed

- Seed ranges are validated up to their last seed: `seed_range` and the seed-split loader accepted ranges running past the `2**63` seed limit, which only failed later when an episode used such a seed. The loader now reports a `ConfigError` naming the split.
- `trajectory_stem` rejects seeds that file discovery could not find again (negative, fractional, boolean or string seeds) instead of writing figures that the dashboard and the report would silently skip.
- `difference_profile` computes skewness and excess kurtosis on rescaled differences, so very small or very large paired differences no longer underflow to a NaN with a runtime warning.
- Earlier fixes recorded in the milestone lists: explicit UTF-8 for file I/O, a CI check against implicit text encodings, a PyTorch encoding-warning filter for Windows, and tolerance of identical seed groups in Welch's test.

### Not yet done

- The experiment runs (throughput re-measurement, pilot, frozen configuration, main run, ablations, sensitivity analysis) and everything that depends on them: committed result summaries and figures, `docs/RESULTS.md`, filled `[pending]` entries in `docs/FROZEN_CONFIG.md`, `docs/COMPUTE_BUDGET.md` and the paper, and the `v1.0.0` version bump and tag.
