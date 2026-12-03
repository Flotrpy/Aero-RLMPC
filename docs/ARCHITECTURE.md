# Architecture

How the `aero_rlmpc` package is organized and how data flows from the simulator to the figures. This guide describes the code as it is; the design intent is in [SPECIFICATION.md](SPECIFICATION.md) (sections 3 and 11) and the methods in [METHODOLOGY.md](METHODOLOGY.md).

> **Educational and non-operational.** Everything here is normalized toy physics with a synthetic atmosphere. Nothing in the package represents a real vehicle or may be used as flight-control guidance.

## Layers

The package is organized bottom-up in the following layers. The dependency direction is mostly downward, with a few deliberate exceptions (for example the residual wrapper in `envs` imports the residual helpers from `controllers`, and `HybridController` reads its run configuration from `training`).

1. `utils`: configuration loading and hashing, seeding, seed splits, input validation.
2. `atmosphere`: density profile and anomaly layers, wind (shear, turbulence, gusts) and their samplers.
3. `dynamics`: vehicle parameters, equations of motion, RK4, linearization, parameter randomization.
4. `envs`: the Gymnasium environment, sensors, scenario construction and wrappers.
5. `controllers`: C1 to C4 behind one interface.
6. `training`: Stable-Baselines3 training pipeline for C3 and C4.
7. `evaluation`: rollouts, per-episode metrics, the paired runner, manifests and statistics.
8. `experiments`: experiment configuration, orchestration and analysis tables.
9. `visualization`: figures, trajectories, animations, the dashboard data layer and the static report.

`dashboard/app.py` (Streamlit) and `scripts/` sit on top of the package.

## Package map

| Package | Modules | Responsibility |
|---|---|---|
| `utils` | `config.py`, `seeding.py`, `splits.py`, `_validation.py` | YAML loading with deep merge and dotted overrides, SHA-256 `config_hash`, named `SeedSequence` streams, `check_disjoint`, `load_seed_splits`, validation helpers that turn bad input into `ConfigError`. |
| `atmosphere` | `density.py`, `sampling.py`, `wind.py`, `turbulence.py`, `gusts.py`, `wind_model.py`, `wind_sampling.py` | Normalized exponential density with Gaussian anomaly layers and its gradient; seeded sampling of atmosphere presets; `PowerLawShear`, `OUTurbulence`, `OneMinusCosineGust`, the combined `WindModel`; wind levels per split. |
| `dynamics` | `params.py`, `model.py`, `integrators.py`, `linearize.py`, `randomization.py` | `VehicleParams`, state and action dimensions, `dynamics` and analytic `continuous_jacobians`, zero-order-hold RK4 `simulate_step`, exact ZOH discrete affine model `linearize_discrete`, per-split vehicle parameter randomization. |
| `envs` | `config.py`, `sensors.py`, `scenarios.py`, `descent_env.py`, `wrappers.py`, `overrides.py` | `DescentEnv` (`AeroRLMPC/Descent-v0`), `EnvConfig`, additive Gaussian sensor noise, `build_scenario` (one scenario per episode seed and split), `ActionRescaleWrapper`, `ResidualActionWrapper`, config overrides used by ablations and sensitivity sweeps. |
| `controllers` | `base.py`, `baseline.py`, `tuning.py`, `mpc.py`, `mpc_config.py`, `mpc_problem.py`, `mpc_tuning.py`, `mpc_benchmark.py`, `ppo.py`, `residual.py`, `hybrid.py` | The `Controller` interface; C1 `BaselineController`; C2 `MPCController` over a CVXPY `MPCProblem`; C3 loading from a run directory; `ResidualConfig`, `combine` and `residual_observation`; C4 `HybridController`. Sanity-tuning and timing-benchmark helpers for C1 and C2. |
| `training` | `config.py`, `hybrid_config.py`, `envs.py`, `callbacks.py`, `checkpoints.py`, `train.py`, `throughput.py` | PPO and hybrid training configuration, `VecNormalize` environments with per-training-seed episode seeds, validation callback that writes `learning_curve.csv`, checkpoint save and resume, the `train` entry point, throughput benchmark. |
| `evaluation` | `rollout.py`, `metrics.py`, `runner.py`, `manifest.py`, `statistics.py`, `sensitivity.py`, `learning.py` | One episode rollout, `EpisodeMetrics`, paired `evaluate` over a split's seeds, `RunManifest`, all statistical procedures, threshold re-scoring, learning-curve summaries (steps to threshold, AUC). |
| `experiments` | `config.py`, `layout.py`, `runner.py`, `analysis.py`, `report.py` | `ExperimentConfig` (kinds `main`, `pilot`, `ablations`, `sensitivity`), the on-disk layout, resumable job orchestration with a process pool, analysis tables and the Markdown report. |
| `visualization` | `style.py`, `plots.py`, `trajectories.py`, `animation.py`, `figure_set.py`, `dashboard_data.py`, `html_report.py` | Figure style and plots from summary tables, replayed trajectories and GIFs, the figure set, the data layer shared by the dashboard, and the self-contained HTML report. |

Configuration lives in `configs/` (`env/`, `controllers/`, `experiments/`); the paths and what each file freezes are listed in [FROZEN_CONFIG.md](FROZEN_CONFIG.md).

## Environment and scenario

`DescentEnv.reset(options={"episode_seed": s, "split": name})` builds a `Scenario` with `build_scenario`. The seed `s` is turned into independent named streams by `episode_rngs` (`initial_state`, `parameters`, `turbulence`, `gusts`, `sensor_noise`, `wind`): each stream is a `numpy.random.Generator` over a `SeedSequence` whose spawn key is derived from the SHA-256 of the stream name. The scenario holds the sampled initial state, atmosphere parameters, vehicle parameters and wind level. The wind model draws its shear, turbulence and gust parameters from the `wind`, `turbulence` and `gusts` streams. Because every random source has its own stream, every controller evaluated on the same seed and split sees the same initial state, parameters, wind and sensor-noise sequence (common random numbers).

The observation is the noisy six-state vector plus a normalized time-to-go (seven numbers). Wind and true parameters are never observed. The environment clips the command into the normalized action box, optionally passes it through a first-order actuator lag, advances the plant with RK4 (four sub-steps per control period of 0.05) and classifies the outcome: `success`, `hard_touchdown`, `tilt_limit`, `out_of_bounds` or `timeout`.

## Controllers

All controllers implement `Controller.reset(seed)` and `Controller.act(observation) -> (action, diagnostics)` with normalized actions `u = [throttle, torque]` in `[0, 1] x [-1, 1]`.

- **C1** `BaselineController`: outer PD on lateral position and velocity gives a saturated desired tilt; PID with anti-windup on the descent-rate error plus gravity feedforward gives throttle; inner PD on tilt gives torque.
- **C2** `MPCController`: each step linearizes the nominal model (nominal vehicle, zero wind, no anomalies) about the current observation and the previous applied action, discretizes it with a ZOH, fills the parameters of a compiled CVXPY problem and solves it with Clarabel. If the solve fails or returns an unusable action, the controller uses the shifted previous plan, then the C1 action. The fallback type is reported in the diagnostics.
- **C3**: a Stable-Baselines3 PPO policy loaded from a run directory, with the saved observation normalizer, evaluated with deterministic actions. During training the action is rescaled from `[-1, 1]` to the action box by `ActionRescaleWrapper`.
- **C4** `HybridController`: solves C2, builds the residual observation (observation, base action, one-step MPC prediction, fallback flag), asks the PPO policy for a deterministic residual, and combines `u = clip(u_base + beta * clip(a, -1, 1))` with `beta = rho_beta * (1, 2)`. The applied action is fed back to the MPC as the previous action. During training `ResidualActionWrapper` runs the same steps inside the environment step, so PPO's action is the residual.

## Data flow

```
configs/ (YAML) + seed splits
        |
        v
episode seed --> SeedSequence streams --> Scenario --> DescentEnv (plant, sensors, outcomes)
                                                          |  observation o_k      ^  action u_k
                                                          v                       |
                                        Controller C1 | C2 | C3 | C4  (reset, act)
                                                          |
                    training (C3, C4 only): SB3 PPO + VecNormalize + checkpoints + manifest.json
                                                          |
                                                          v
        evaluation.runner: paired episodes per split --> EpisodeMetrics --> episode CSV per controller, seed and split
                                                          |
                                                          v
        experiments.analysis: statistics (Wilson, McNemar, bootstrap, tests, Holm) --> results/summaries/<experiment>/*.csv, report.md
                                                          |
                                                          v
        visualization: figures/<experiment>/ (PNG, PDF, GIF) --> dashboard/app.py (Streamlit) or figures/<experiment>/report.html
```

Stages and files:

1. `scripts/run_experiment.py` builds a `Plan` from `configs/experiments/<name>.yaml` and runs the stages `train`, `evaluate` and `analyze` (or `all`). Training runs go to `results/raw/<experiment>/runs/<condition>/<controller>_seed<N>/` with `model.zip`, `vecnormalize.pkl`, `state.json` checkpoints, `learning_curve.csv` and `manifest.json`. Evaluation episodes go to `results/raw/<experiment>/evaluation/<condition>/<controller>[_seed<N>]_<split>.csv` with a `.meta.json` next to each. `results/raw/` is git-ignored.
2. `scripts/analyze_experiment.py` reads those files and writes the summary tables (`success_rates`, `failure_categories`, `descriptive`, `comparisons`, `per_seed_tests`, `learning_efficiency`, `learning_curves`, `compute`, plus `hypothesis_tests` for the main experiment, `pilot_selection` and `ablation_effects` for pilots and ablations, `sensitivity_sweeps` and `sensitivity_thresholds` for sensitivity), `environment.json` and `report.md` into `results/summaries/<experiment>/`. These are the only result files that are committed.
3. `scripts/make_figures.py` and `scripts/make_report.py` read only the summary tables (and, for trajectory replays, the saved run directories) and write `figures/<experiment>/`. `dashboard/app.py` reads the same tables and shows the message "No experiment results yet" when none exist.

The standalone scripts `scripts/train.py`, `scripts/evaluate.py`, `scripts/tune_baseline.py`, `scripts/tune_mpc.py`, `scripts/benchmark_mpc.py` and `scripts/benchmark_throughput.py` call into `training`, `evaluation`, `controllers` and `training.throughput` directly.

## Hierarchy of the data

Two levels are kept apart everywhere (see [METHODOLOGY.md](METHODOLOGY.md)): level L1, the independent training seed (C3 and C4 only), and level L2, the matched evaluation episode. One evaluation CSV row is one episode of one controller (and one training seed for C3 and C4). The statistics module takes per-seed aggregates for L1 inference and episode vectors for L2 inference; nothing in the analysis treats episodes as independent training replicates.

## Provenance

Each training run writes `manifest.json` (`RunManifest`): configuration hash, git commit and dirty flag, package versions, CPU information, device, seed, timestamps in UTC and America/New_York, steps completed, status and checkpoint list. The experiment manifest summarizes all runs of an experiment. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
