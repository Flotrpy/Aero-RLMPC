# Commit Progress

Tracker for the project-wide commit target described in section 16 of [SPECIFICATION.md](SPECIFICATION.md).

| Item | Value |
|---|---|
| Project-wide target | 300 meaningful commits |
| Total meaningful commits completed | 16 |
| Latest completed milestone | M1, Atmosphere (local checks passed; GitHub Actions has not yet produced a run for this repository) |
| Date of latest recorded milestone (EST) | 2026-12-02 |

## Commits per milestone

Planned counts are estimates from section 14.2 of the specification, not quotas.

| Milestone | Name | Planned (estimate) | Completed |
|---|---|---|---|
| M0 | Foundation | 14 | 10 |
| M1 | Atmosphere | 20 | 6 |
| M2 | Dynamics | 20 | 0 |
| M3 | Environment | 24 | 0 |
| M4 | Disturbances and uncertainty | 20 | 0 |
| M5 | Baseline (C1) | 12 | 0 |
| M6 | MPC-inspired (C2) | 32 | 0 |
| M7 | Standalone PPO (C3) | 24 | 0 |
| M8 | Hybrid (C4) | 24 | 0 |
| M9 | Evaluation and statistics | 28 | 0 |
| M10 | Experiments | 24 | 0 |
| M11 | Visualization and dashboard | 24 | 0 |
| M12 | Documentation and paper | 20 | 0 |
| M13 | Hardening and release | 14 | 0 |
| | **Total** | **300** | **16** |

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

## Remaining work

- GitHub Actions has not produced any run since the M0 push, although the workflow is registered and active. The repository's Actions settings need checking before CI can be counted as green.
- M2 (Dynamics) is next: normalized 2D rigid-body model, RK4 integration, analytic Jacobians and zero-order-hold discretization, with tests.
- Milestones M3 to M13 have not started.

## Counting rules

- Only meaningful commits on `main` count.
- Empty, duplicate and artificial commits are never counted or created.
- Counts are updated in the commit that completes or advances a milestone.
