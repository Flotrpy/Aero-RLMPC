# Aero-RLMPC

[![CI](https://github.com/Flotrpy/Aero-RLMPC/actions/workflows/ci.yml/badge.svg)](https://github.com/Flotrpy/Aero-RLMPC/actions/workflows/ci.yml)

Aero-RLMPC is a research project that studies whether a model-based predictive controller combined with a residual reinforcement-learning policy can improve robustness and consistency in a simulated 2D descent task. Four controllers are compared on identical, paired test conditions: a cascaded PD/PID baseline, an MPC-inspired controller, a standalone PPO policy, and a hybrid that adds a bounded PPO residual to the MPC action.

> **Educational and non-operational.** This project uses normalized toy physics and a synthetic atmosphere. It is a simulation study for learning and research purposes only. It is not flight-control guidance, is not validated against any real vehicle, and must not be used to control, design or certify any real system.

## Research question

> **"Can combining a model-based predictive controller with a residual reinforcement-learning policy improve robustness and consistency in a simulated descent environment under uncertain atmospheric conditions?"**

## Controllers

1. **Baseline (C1):** cascaded PD/PID controller.
2. **MPC-inspired (C2):** linearized quadratic program on a nominal model, solved with CVXPY and Clarabel.
3. **PPO (C3):** standalone Proximal Policy Optimization policy (Stable-Baselines3, PyTorch CPU).
4. **Hybrid (C4):** `u = clip(u_MPC + beta * a_RL)`, a bounded residual PPO policy on top of the MPC action.

## Project status

Completed: **M0, repository foundation** (packaging, configuration and seeding utilities, seed splits, tests and CI), **M1, synthetic atmosphere** (normalized exponential density with Gaussian anomaly layers, its analytic gradient, and seeded sampling of atmosphere parameters for training and held-out presets), **M2, vehicle dynamics** (normalized vehicle parameters, 2D rigid-body equations of motion with quadratic drag relative to the air, zero-order-hold RK4 integration, analytic Jacobians and an exact ZOH discrete affine linearization), **M3, environment** (Gymnasium environment `AeroRLMPC/Descent-v0` with seeded scenarios, sensor noise, soft-landing and failure outcomes, touchdown interpolation and the shaped reward), **M4, disturbances and uncertainty** (power-law shear, Ornstein–Uhlenbeck turbulence, 1−cosine gusts, wind levels and vehicle-parameter randomization per split, optional actuator lag, and identical disturbance realizations for every controller at a given episode seed), **M5, baseline controller C1** (common controller interface, cascaded PD/PID with gravity feedforward, episode rollouts, and gains frozen by a documented grid search on calm conditions using validation seeds) and **M6, MPC-inspired controller C2** (one DPP-compliant CVXPY quadratic program per step on a nominal linearization, solved with Clarabel, with a DARE terminal cost, soft tilt and altitude limits, a shifted-plan then baseline fallback chain, sanity-tuned weights and a recorded timing benchmark). **M7, standalone PPO C3** (Stable-Baselines3 PPO with action rescaling, observation normalization, training seeds disjoint from every evaluation split, checkpoints, run manifests, resumable training, a training CLI and a throughput benchmark) and **M8, hybrid C4** (MPC-inspired base action plus a bounded, zero-initialized residual PPO correction, applied-action feedback to the MPC, hybrid training and resumption, and a hybrid throughput benchmark) and **M9, evaluation and statistics** (per-episode metrics, a paired evaluation runner with common random numbers, Wilson intervals, McNemar, estimand-driven paired tests with documented zero handling, hierarchy-aware bootstrap, seed-level comparisons, a Tango score non-inferiority test that requires an explicit margin, Holm correction, threshold sensitivity re-scoring and an evaluation CLI) are also complete, as are **M10, experiment tooling** (resumable orchestration, analysis tables and a report generator; the experiment runs themselves have not been executed yet) and **M11, visualization and dashboard** (publication figures, replayed trajectories and GIF animations, a local Streamlit dashboard and a static HTML report, all built from committed summary tables). No real experiment results exist yet: the figures, dashboard and report are developed and tested only against synthetic fixtures and show a clear message when no summaries are present. **M12, documentation and paper** is complete as a draft: an architecture guide, a reproducibility guide, a reference audit with a verified bibliography (one reference of the original list was removed because its content could not be confirmed), a paper draft whose methods follow the code and whose results are all marked `[pending]`, citation metadata and documentation tests. **M13, hardening and release preparation** is done except for the steps that need results: property-based, end-to-end and golden-metric regression tests, repository hygiene files, a manual and weekly slow-test workflow and a release checklist. The experiment runs and the results that fill the paper have not been done, so the version stays `0.1.0` and no release is tagged.

Remaining before the `v1.0.0` release: run the experiments, commit the summaries and figures, fill the `[pending]` markers and tag, following [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md). The milestone plan is in [docs/SPECIFICATION.md](docs/SPECIFICATION.md) and the progress tracker in [docs/COMMIT_PROGRESS.md](docs/COMMIT_PROGRESS.md).

## Running experiments

Experiment configurations are in `configs/experiments/`. `python scripts/run_experiment.py --config configs/experiments/main.yaml --dry-run` prints the plan and estimated hours; see [docs/RUNNING_EXPERIMENTS.md](docs/RUNNING_EXPERIMENTS.md) for the Windows PowerShell walkthrough (including figures, `streamlit run dashboard/app.py` and the static report), [docs/COMPUTE_BUDGET.md](docs/COMPUTE_BUDGET.md), [docs/FROZEN_CONFIG.md](docs/FROZEN_CONFIG.md) and [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Requirements

- Python 3.11 or 3.12
- Git 2.29 or newer (the repository uses SHA-256 object IDs, which older Git versions cannot clone)

## Setup on Windows (PowerShell)

Clone the repository and enter it:

```powershell
git clone https://github.com/Flotrpy/Aero-RLMPC.git
```

```powershell
Set-Location Aero-RLMPC
```

Create and activate a virtual environment. If activation is blocked, run the `Set-ExecutionPolicy` line once.

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

```powershell
py -3.11 -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies, with the CPU-only PyTorch build first:

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```powershell
pip install -r requirements-dev.txt
```

```powershell
pip install -e . --no-deps
```

Run the checks:

```powershell
ruff check .
```

```powershell
ruff format --check .
```

```powershell
pytest -m "not slow"
```

## Setup on Linux and macOS

```bash
git clone https://github.com/Flotrpy/Aero-RLMPC.git
cd Aero-RLMPC
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pip install -e . --no-deps
ruff check . && ruff format --check .
pytest -m "not slow"
```

On macOS, the default PyPI `torch` wheel is CPU-only, so `pip install torch` without the index URL is sufficient.

## Repository layout

```
Aero-RLMPC/
├── .github/workflows/ci.yml · slow.yml
├── .pre-commit-config.yaml
├── aero_rlmpc/
│   ├── __init__.py
│   ├── controllers/      base.py · baseline.py · tuning.py · mpc.py · mpc_config.py · mpc_problem.py · mpc_tuning.py · mpc_benchmark.py · ppo.py · residual.py · hybrid.py
│   ├── evaluation/       rollout.py · manifest.py · metrics.py · runner.py · statistics.py · sensitivity.py · learning.py
│   ├── experiments/      config.py · layout.py · runner.py · analysis.py · report.py
│   ├── visualization/    style.py · plots.py · trajectories.py · animation.py · figure_set.py · dashboard_data.py · html_report.py
│   ├── training/         config.py · envs.py · callbacks.py · checkpoints.py · train.py · throughput.py · hybrid_config.py
│   ├── atmosphere/       _checks.py · density.py · sampling.py · wind.py · turbulence.py · gusts.py · wind_model.py · wind_sampling.py
│   ├── dynamics/         params.py · model.py · integrators.py · linearize.py · randomization.py
│   ├── envs/             config.py · sensors.py · scenarios.py · descent_env.py · wrappers.py · overrides.py
│   └── utils/            config.py · seeding.py · splits.py · _validation.py
├── dashboard/            app.py
├── configs/controllers/  baseline.yaml · mpc.yaml · ppo.yaml · hybrid.yaml
├── configs/experiments/  pilot.yaml · main.yaml · ablations.yaml · sensitivity.yaml
├── configs/env/          atmosphere.yaml · default.yaml · splits.yaml · vehicle.yaml · vehicle_randomization.yaml · wind.yaml
├── results/              summaries/ (baseline_tuning.csv · mpc_tuning.csv) · benchmarks/ (mpc_timing.json · throughput.json)
├── scripts/              tune_baseline.py · tune_mpc.py · benchmark_mpc.py · train.py · benchmark_throughput.py · evaluate.py · run_experiment.py · analyze_experiment.py · make_figures.py · make_report.py
├── docs/                 SPECIFICATION.md · ARCHITECTURE.md · REPRODUCIBILITY.md · REFERENCES.md · COMMIT_PROGRESS.md · COMPUTE_BUDGET.md · FROZEN_CONFIG.md · METHODOLOGY.md · RUNNING_EXPERIMENTS.md · RELEASE_CHECKLIST.md
├── paper/                paper.md · references.bib · README.md
├── tests/                conftest.py · unit/ · integration/ · regression/
├── CHANGELOG.md
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
├── MANIFEST.in
├── README.md
├── SECURITY.md
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Documentation

- [Technical specification](docs/SPECIFICATION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Reference audit](docs/REFERENCES.md)
- [Paper draft](paper/paper.md) (results pending; build notes in [paper/README.md](paper/README.md))
- [Commit progress](docs/COMMIT_PROGRESS.md)
- [Release checklist](docs/RELEASE_CHECKLIST.md) and [changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md) and [security policy](SECURITY.md)
- [Methodology](docs/METHODOLOGY.md)
- [Compute budget](docs/COMPUTE_BUDGET.md)
- [Frozen configuration](docs/FROZEN_CONFIG.md)
- [Running experiments](docs/RUNNING_EXPERIMENTS.md)

## License

Released under the [MIT License](LICENSE).

## Citing

If you use this software, please cite it with the metadata in [CITATION.cff](CITATION.cff):

> Shaik, Affan. *Aero-RLMPC* (version 0.1.0). https://github.com/Flotrpy/Aero-RLMPC

The paper draft has no results yet and should not be cited for any finding.

## Author

Affan Shaik
