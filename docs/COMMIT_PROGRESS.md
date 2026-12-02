# Commit Progress

Tracker for the project-wide commit target described in section 16 of [SPECIFICATION.md](SPECIFICATION.md).

| Item | Value |
|---|---|
| Project-wide target | 300 meaningful commits |
| Total meaningful commits completed | 10 |
| Latest completed milestone | M0, Foundation (local checks passed; first GitHub Actions run pending push) |
| Date of latest recorded milestone (EST) | 2026-12-02 |

## Commits per milestone

Planned counts are estimates from section 14.2 of the specification, not quotas.

| Milestone | Name | Planned (estimate) | Completed |
|---|---|---|---|
| M0 | Foundation | 14 | 10 |
| M1 | Atmosphere | 20 | 0 |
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
| | **Total** | **300** | **10** |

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

## Remaining work

- Confirm the first GitHub Actions run is green on all four matrix jobs once M0 is pushed.
- M1 (Atmosphere) is next: normalized density profile, anomaly layers and parameter sampling, with tests.
- Milestones M2 to M13 have not started.

## Counting rules

- Only meaningful commits on `main` count.
- Empty, duplicate and artificial commits are never counted or created.
- Counts are updated in the commit that completes or advances a milestone.
