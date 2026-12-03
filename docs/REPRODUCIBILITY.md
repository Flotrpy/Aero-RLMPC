# Reproducibility

What is fixed, what is recorded, and the exact commands to regenerate every table and figure. The study is an educational, non-operational simulation; reproducibility here means that another person can re-run the same seeded experiments and obtain the same tables up to documented numerical tolerance.

No experiment results exist yet. The commands below are the procedure; the numbers they produce are not part of the repository until the author has run them.

## Seeds and splits

Seed ranges live in `configs/env/splits.yaml` and are checked to be pairwise disjoint when loaded (`check_disjoint`). The `train` range lists the training seeds of the learned controllers. The other ranges are episode seeds of evaluation splits.

| Split | Seeds | Count | Used for |
|---|---|---|---|
| `train` | 0 to 9 | 10 | Independent training seeds of C3 and C4 (policy initialization and training stream) |
| `validation` | 50000 to 50049 | 50 | Learning curves, tuning, pilot selection |
| `id_test` | 100000 to 100199 | 200 | In-distribution evaluation |
| `ood_wind` | 200000 to 200199 | 200 | Held-out: severe wind |
| `ood_atmos` | 300000 to 300199 | 200 | Held-out: atmosphere and anomaly layers |
| `ood_combined` | 400000 to 400199 | 200 | Held-out: severe wind with all parameters shifted |
| `calm_nominal` | 500000 to 500049 | 50 | Sanity check |

Environment conditions per split (wind levels, atmosphere preset, vehicle-parameter preset) are in `configs/env/wind.yaml`, `atmosphere.yaml` and `vehicle_randomization.yaml`. The sampled signed offsets use a random sign, so the shifted parameter ranges are symmetric around the nominal value.

How the seeds are used:

- **Evaluation:** an episode seed is expanded into independent named random streams (`initial_state`, `parameters`, `turbulence`, `gusts`, `sensor_noise`, `wind`). All controllers evaluated on the same seed face the same scenario (common random numbers). The `train` split cannot be evaluated: `EvaluationSpec` rejects it.
- **Training:** each training seed draws its training episodes from its own `SeedSequence` stream. The episode seeds are `10**9` plus a draw below `2**62`, so they never fall in any evaluation range (all of which lie below 10**6). Training environments use the `train` conditions (light and moderate wind, in-range parameters); validation episodes use the `validation` seeds.
- **Torch and NumPy:** training calls `seed_everything` with deterministic algorithms and one torch thread; one thread per job is also the setting in the shipped configs.

The 10 training seeds, 1,000,000 steps per seed and the fallback (500,000 steps, 5 seeds) are in `configs/experiments/main.yaml`. The decision between them is recorded in [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md) and the experiment manifest reports the steps and seeds actually completed.

## Configuration hashing

`aero_rlmpc.utils.config.config_hash` serializes a resolved configuration mapping to canonical JSON (sorted keys, compact separators, `allow_nan=False`) and returns its SHA-256 hex digest. The training hash covers the resolved PPO settings, for the hybrid also the residual settings and the controller YAML files (so the MPC and baseline settings are included), and the environment YAML files (`configs/env/`). An experiment configuration has its own hash (`ExperimentConfig.hash`).

Consequences:

- Changing any value that affects a run changes its hash.
- `scripts/train.py --resume` and the experiment runner refuse to resume a run whose stored hash, training seed or controller differs from the requested one.
- Frozen settings are documented in [FROZEN_CONFIG.md](FROZEN_CONFIG.md) and must be committed before the main experiment runs.

## Manifests

**Run manifest** (`manifest.json` in every training run directory, written by `aero_rlmpc.evaluation.manifest`): controller, training seed, configuration hash, git commit and dirty flag, package versions (Python, NumPy, PyTorch, Stable-Baselines3, Gymnasium, CVXPY, Clarabel), CPU information, device, UTC and America/New_York timestamps, steps completed and total, status (`running`, `completed` or `interrupted`), checkpoint list, resume count, configuration directory and details such as the seed splits.

**Experiment manifest** (`experiment_manifest.json` at the root of `results/raw/<experiment>/`): experiment name, kind and configuration hash, the planned budget decision, the plan (conditions, number of jobs, evaluation splits), the training runs with their statuses, the seeds completed per controller, incomplete runs, which evaluations are complete or missing, provenance (git commit, dirty flag, packages, CPU) and the stages run so far.

**Evaluation metadata:** every episode CSV has a `.meta.json` next to it recording its completion status and episode count, so an evaluation that was interrupted is detected and redone instead of being analyzed.

A `git_dirty: true` flag in a manifest means the code differed from the recorded commit; results from a dirty tree should not be reported as results of that commit.

## Checkpoints and resumption

Checkpoints are written every 50,000 steps (`checkpoint_freq`). A checkpoint holds the SB3 model, the `VecNormalize` statistics and a `state.json` with the step counter and NumPy and PyTorch RNG states. Resuming continues the step counter and keeps the normalization statistics. Raw checkpoints and logs are git-ignored.

## Exact commands

PowerShell, from the repository root with the virtual environment active (installation is in [../README.md](../README.md)). Long runs are meant to happen on the author's own computer. The full walkthrough with explanations is [RUNNING_EXPERIMENTS.md](RUNNING_EXPERIMENTS.md).

Check the installation:

```powershell
ruff check .
```
```powershell
ruff format --check .
```
```powershell
pytest -m "not slow"
```

Measure throughput and print the plan and estimate:

```powershell
python scripts/benchmark_throughput.py --workers 1 4
```
```powershell
python scripts/run_experiment.py --config configs/experiments/main.yaml --dry-run --workers 4
```

Pilot (validation seeds only), then freeze the settings in `docs/FROZEN_CONFIG.md` and the YAML files and commit them:

```powershell
python scripts/run_experiment.py --config configs/experiments/pilot.yaml --workers 4
```

Main experiment, ablations and sensitivity sweeps (re-running the same command resumes interrupted work and skips completed jobs):

```powershell
python scripts/run_experiment.py --config configs/experiments/main.yaml --workers 4
```
```powershell
python scripts/run_experiment.py --config configs/experiments/ablations.yaml --workers 4
```
```powershell
python scripts/run_experiment.py --config configs/experiments/sensitivity.yaml --workers 4
```

Train, resume and evaluate a single learned controller:

```powershell
python scripts/train.py --controller hybrid --seed 0 --run-dir results/raw/hybrid_seed0
```
```powershell
python scripts/train.py --resume results/raw/hybrid_seed0 --controller hybrid --seed 0
```
```powershell
python scripts/evaluate.py --controller hybrid --run-dir results/raw/hybrid_seed0 --split id_test
```

Regenerate the summary tables, figures, report and dashboard from raw results or from committed summaries:

```powershell
python scripts/analyze_experiment.py --config configs/experiments/main.yaml
```
```powershell
python scripts/make_figures.py --experiment main
```
```powershell
python scripts/make_report.py --experiment main
```
```powershell
streamlit run dashboard/app.py
```

The figures, the static report and the dashboard read only `results/summaries/<experiment>/` (and `figures/<experiment>/`). To rebuild a table or figure from committed summaries alone, run the last three commands without the raw results.

Re-run the sanity tuning and benchmarks whose outputs are committed (`results/summaries/baseline_tuning.csv`, `results/summaries/mpc_tuning.csv`, `results/benchmarks/mpc_timing.json`, `results/benchmarks/throughput.json`):

```powershell
python scripts/tune_baseline.py
```
```powershell
python scripts/tune_mpc.py
```
```powershell
python scripts/benchmark_mpc.py
```

The benchmark files record the machine they were produced on; they describe that machine, not the author's computer.

## What to record with a reported result

For every number in the paper: the experiment name and configuration hash, the git commit of the code, the number of independent training seeds and the number of evaluation episodes (separately), the analysis level (L1 or L2) and the test used. The reproducibility statement of the paper ([../paper/paper.md](../paper/paper.md), section 11) collects these once results exist.

## Known limits of reproducibility

- Bit-identical results across operating systems, BLAS builds or CVXPY and Clarabel versions are not promised; statistical tables are expected to agree within tolerance, and package versions are recorded in every manifest.
- Wall-clock timings depend on the machine and on background load.
- Parallel workers do not change results (each job is seeded independently), but a changed worker count changes wall-clock time.
