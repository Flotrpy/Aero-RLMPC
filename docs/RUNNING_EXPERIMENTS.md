# Running experiments

Step by step on Windows PowerShell. Runs can take many hours; start them in the evening and let them run overnight. Raw results go to `results/raw/` (git-ignored); only summaries are committed.

Use `--workers N` to run independent seed jobs in parallel processes. A good choice is the number of physical CPU cores (each job uses one torch thread). The default is 1.

## 1. Setup check

```powershell
Set-Location Aero-RLMPC
```
```powershell
.\.venv\Scripts\Activate.ps1
```
```powershell
pytest -m "not slow"
```

## 2. Re-measure throughput

```powershell
python scripts/benchmark_throughput.py --workers 1 4
```

Note the measured rates in [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md).

## 3. Dry-run plan

Prints the jobs and the estimated hours, and runs nothing.

```powershell
python scripts/run_experiment.py --config configs/experiments/main.yaml --dry-run --workers 4
```

## 4. Pilot (validation seeds only)

```powershell
python scripts/run_experiment.py --config configs/experiments/pilot.yaml --workers 4
```

The summaries are in `results/summaries/pilot/` (`pilot_selection.csv`, `ablation_effects.csv`, `report.md`).

## 5. Fill FROZEN_CONFIG.md

Edit [FROZEN_CONFIG.md](FROZEN_CONFIG.md), replace every `[pending: pilot]`, update the YAML files accordingly (including `budget:` in `main.yaml`, and `analysis.non_inferiority` only with a written justification), and commit before the main run.

## 6. Main experiment

```powershell
python scripts/run_experiment.py --config configs/experiments/main.yaml --workers 4
```

If it is interrupted (Ctrl+C, reboot, sleep), run the same command again: completed runs are skipped and interrupted training resumes from its last checkpoint. To run a subset: `--controllers hybrid --seeds 0 1`.

## 7. Ablations

```powershell
python scripts/run_experiment.py --config configs/experiments/ablations.yaml --workers 4
```

## 8. Sensitivity

Needs the completed main runs.

```powershell
python scripts/run_experiment.py --config configs/experiments/sensitivity.yaml --workers 4
```

## 9. Analysis

The `all` stage already analyzes. To redo only the analysis:

```powershell
python scripts/analyze_experiment.py --config configs/experiments/main.yaml
```

Tables and `report.md` are written to `results/summaries/<experiment>/`.

## 10. Dashboard and figures

All of these read only the committed summary tables in `results/summaries/<experiment>/` (and, for the trajectory viewer, figures in `figures/<experiment>/`). They never train anything. With no summaries present they show the message "No experiment results yet" instead of any numbers.

Write the summary tables for the experiment (skip this if they already exist):

```powershell
python scripts/analyze_experiment.py --config configs/experiments/main.yaml
```

Write the publication figures as PNG and PDF to `figures/main/`:

```powershell
python scripts/make_figures.py --experiment main
```

Useful options: `--format png`, `--figures success_rates degradation`, `--condition nominal`, and `--episode-distributions --raw-root results/raw/main` for per-episode box plots from the raw records. To replay evaluation episodes (the same seed for every controller) and save a GIF as well, add `--trajectory-seed <seed from the id_test range> --animate`; learned controllers are included with `--trajectory-controllers baseline mpc ppo hybrid --raw-root results/raw/main`.

Start the local dashboard (pages: Overview, Controller comparison, Touchdown errors, Tracking & effort, Robustness, Training, Statistics, Trajectory viewer):

```powershell
streamlit run dashboard/app.py
```

If Streamlit is a problem, write a self-contained static HTML report with the embedded figures instead:

```powershell
python scripts/make_report.py --experiment main
```

The report is written to `figures/main/report.html`; open it in any browser.

## 11. Commit only the summaries and figures

```powershell
git add results/summaries figures docs/FROZEN_CONFIG.md docs/COMPUTE_BUDGET.md configs/experiments
```
```powershell
git status
```

`results/raw/` stays ignored; do not add it.
