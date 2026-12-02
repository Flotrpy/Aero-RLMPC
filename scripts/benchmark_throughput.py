from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aero_rlmpc.training import (
    load_ppo_config,
    run_throughput_benchmark,
    write_throughput,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure environment steps per second for C1 and C2 rollouts and C3 PPO training "
            "and estimate the runtime of the planned runs (docs/SPECIFICATION.md section 7.2)."
        )
    )
    parser.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs" / "controllers" / "ppo.yaml"
    )
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--episodes", type=int, default=5, help="rollout episodes for C1 and C2")
    parser.add_argument("--train-steps", type=int, default=4096, help="environment steps for C3")
    parser.add_argument("--workers", type=int, default=1, help="parallel workers for estimates")
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "results" / "benchmarks" / "throughput.json"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run_throughput_benchmark(
            load_ppo_config(args.config),
            args.config_dir,
            args.episodes,
            args.train_steps,
            args.workers,
        )
    except ValueError as exc:
        parser.error(str(exc))
    write_throughput(args.output, result)
    for key in ("c1", "c2", "c3"):
        entry = result[key]
        print(
            f"{key.upper()}: {entry['env_steps_per_second']:.0f} env steps/s "
            f"over {entry['steps']} steps"
        )
    for item in result["estimates"]:
        print(
            f"{item['name']}: C3 {item['c3_hours']:.2f} h, "
            f"C4 >= {item['c4_hours_lower_bound']:.2f} h "
            f"({item['steps']} steps x {item['seeds']} seeds, {item['workers']} worker(s))"
        )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
