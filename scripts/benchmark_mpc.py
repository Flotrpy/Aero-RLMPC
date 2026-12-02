from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aero_rlmpc.controllers.mpc_benchmark import (
    BENCHMARK_SEED_SPLIT,
    BENCHMARK_SPLIT,
    run_mpc_benchmark,
    write_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure the per-step solve time and closed-loop throughput of the MPC-inspired "
            "controller C2 (docs/SPECIFICATION.md section 7.2)."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--split", default=BENCHMARK_SPLIT, help="environment conditions split")
    parser.add_argument("--seed-split", default=BENCHMARK_SEED_SPLIT, help="episode seed range")
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "results" / "benchmarks" / "mpc_timing.json"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run_mpc_benchmark(args.config_dir, args.episodes, args.split, args.seed_split)
    except ValueError as exc:
        parser.error(str(exc))
    write_benchmark(args.output, result)
    timing = result["solve_time_seconds"]
    print(
        f"{result['steps']} steps over {result['episodes']} episodes; solve time "
        f"mean {1e3 * timing['mean']:.2f} ms, median {1e3 * timing['median']:.2f} ms, "
        f"p95 {1e3 * timing['p95']:.2f} ms, max {1e3 * timing['max']:.2f} ms; "
        f"{result['env_steps_per_second']:.0f} env steps/s"
    )
    print(f"fallbacks {result['fallback_counts']}; wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
