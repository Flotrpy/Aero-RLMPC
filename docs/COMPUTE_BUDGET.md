# Compute budget

Procedure of [SPECIFICATION.md](SPECIFICATION.md) section 7.2. The measured numbers below come from `results/benchmarks/throughput.json` and describe the machine named there, not the author's computer. The decision is recorded at the end and is still pending.

## Procedure

1. Run `python scripts/benchmark_throughput.py` on the computer that will run the experiments. It writes `results/benchmarks/throughput.json` with the environment steps per second of C1 and C2 rollouts and of C3 and C4 training, plus hardware and package versions.
2. Estimated hours = steps x seeds x conditions / (measured steps per second x parallel workers) / 3600. `python scripts/run_experiment.py --config configs/experiments/main.yaml --dry-run --workers N` applies this formula to the planned jobs.
3. Run the pilot (3 seeds x 100k steps, validation seeds only). Pilot results are never mixed with main results.
4. Choose `target`, `fallback_steps`, `fallback_seeds` or `fallback_both`, write it in the `budget:` field of the experiment configurations and record it below before the main runs start.

## Measured throughput (benchmark of 2026-12-03)

Machine: Linux x86_64 container, 4 CPU cores, Python 3.12.3, PyTorch 2.15.0 (CPU), one torch thread, one worker. Not the author's computer.

| Controller | Quantity | Environment steps per second |
|---|---|---|
| C1 baseline | rollout, calm-nominal validation seeds | 1443 |
| C2 MPC-inspired | rollout, calm-nominal validation seeds | 148 |
| C3 PPO | training, 4096 steps | 559 |
| C4 hybrid | training, 2048 steps | 132 |

## Estimated training hours from that benchmark

Multi-worker columns assume linear scaling across independent runs and are not measured.

| Scenario | Steps | Seeds | C3 hours, 1 worker | C4 hours, 1 worker | C3 hours, 4 workers | C4 hours, 4 workers |
|---|---|---|---|---|---|---|
| target | 1,000,000 | 10 | 4.97 | 20.97 | 1.24 | 5.24 |
| fallback_steps | 500,000 | 10 | 2.48 | 10.48 | 0.62 | 2.62 |
| fallback_seeds | 1,000,000 | 5 | 2.48 | 10.48 | 0.62 | 2.62 |
| fallback_both | 500,000 | 5 | 1.24 | 5.24 | 0.31 | 1.31 |

For the shipped `main.yaml` the dry run adds the evaluation of 18,700 paired episodes and gives about 30.6 hours on one worker and 7.6 hours on four workers with this benchmark. The pilot, ablation and sensitivity plans are larger than their training-only figures suggest; run `--dry-run` for each configuration with the rates measured on your computer.

## Decision: [pending: author's throughput re-measurement on their computer]

- Budget decision (`target` / `fallback_steps` / `fallback_seeds` / `fallback_both`): [pending: author's throughput re-measurement on their computer]
- Workers used: [pending: author's throughput re-measurement on their computer]
- Date and machine: [pending: author's throughput re-measurement on their computer]
- Reason: [pending: author's throughput re-measurement on their computer]

Whatever is decided, the experiment manifest records the steps and seeds actually completed, and incomplete runs are labeled incomplete.
