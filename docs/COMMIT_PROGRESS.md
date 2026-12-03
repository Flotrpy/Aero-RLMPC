# Commit Progress

Tracker for the project-wide commit target described in section 16 of [SPECIFICATION.md](SPECIFICATION.md).

| Item | Value |
|---|---|
| Project-wide target | 300 meaningful commits |
| Total meaningful commits completed | 84 |
| Latest completed milestone | M9, Evaluation and statistics (local checks passed on Python 3.11, 3.12 and 3.13) |
| Date of latest recorded milestone (EST) | 2026-12-02 |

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
| M10 | Experiments | 24 | 0 |
| M11 | Visualization and dashboard | 24 | 0 |
| M12 | Documentation and paper | 20 | 0 |
| M13 | Hardening and release | 14 | 0 |
| | **Total** | **300** | **84** |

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

## CI status

- M0 (`80950d5`), M1 (`172a735`) and M2 (`1a9162e`): GitHub Actions passed on all four jobs (Ubuntu and Windows, Python 3.11 and 3.12).
- M3 (`9b35ad4`): failed on the two Windows jobs. Two tests read YAML files with the platform default encoding (cp1252 on Windows) and misread the `§` character. Fixed in `fix: read and write test files with explicit UTF-8 encoding`, and CI now sets `PYTHONWARNDEFAULTENCODING=1` so any implicit encoding fails on every platform.
- `cbb3ba6` (encoding fix), M5 (`048a05a`), M6 (`7db2d63`): passed on all four jobs.
- M7 (`ede0511`) and M8 (`71c57cf`): failed on the two Windows jobs. On Windows, PyTorch's `torch._inductor.cpp_builder` calls `locale.getpreferredencoding()` at import, which raises an EncodingWarning under `PYTHONWARNDEFAULTENCODING=1`. Fixed with a warning filter scoped to that module in `fix: ignore PyTorch inductor encoding warning on Windows`.
- Later pushes are checked when GitHub reports their runs.

## Remaining work

- M10 (Experiments) is next: re-measured throughput and budget decision, pilot on validation seeds, frozen configuration, main runs, ablations and sensitivity analysis.
- Before M10 analysis: add the remaining §9 pieces not yet built in M9 — paired t-test and trimmed-mean sensitivity analyses for the mean estimand, and training-efficiency metrics (steps to threshold, learning-curve AUC).
- Compute budget: measured C4 training throughput is about 130 steps per second on one process (`results/benchmarks/throughput.json`), about 21 hours for 1M steps × 10 seeds on one core. Re-measure on the author's machine before the M10 budget decision.
- M10 pilot: PPO with the default settings showed an unstable learning signal in a 150k-step calm check (validation success peaked at 0.9 and ended at 0.0). The pilot must decide, on validation seeds only, on learning-rate schedule, clip range and reward normalization before the main runs.
- Compute budget: C2 runs at about 180 environment steps per second on one process (`results/benchmarks/mpc_timing.json`), which bounds C4 training throughput. The M7/M10 throughput benchmark decides the target-vs-fallback budget (spec §7).
- M10 pilot: revisit the C1 tuning protocol. Success is saturated on calm conditions, so the tie-break selects the least aggressive gains; the pilot should decide, on validation seeds only, whether C1 is re-tuned with disturbances on before the main experiments.
- Milestones M7 to M13 have not started.

## Counting rules

- Only meaningful commits on `main` count.
- Empty, duplicate and artificial commits are never counted or created.
- Counts are updated in the commit that completes or advances a milestone.
