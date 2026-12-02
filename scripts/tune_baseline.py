from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aero_rlmpc.controllers.tuning import GRIDS, run_tuning

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Grid-search the C1 baseline gains on calm, nominal conditions using the "
            "validation seed range (docs/SPECIFICATION.md section 6.1 and 8.5)."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "configs" / "controllers" / "baseline.yaml"
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=REPO_ROOT / "results" / "summaries" / "baseline_tuning.csv",
    )
    parser.add_argument("--grid", choices=sorted(GRIDS), default="coarse")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        best, results = run_tuning(
            args.config_dir, args.episodes, args.output, args.results, args.grid
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(
        f"evaluated {len(results)} grid points; best success rate {best.success_rate:.3f}, "
        f"mean touchdown speed {best.mean_touchdown_speed:.4f}, "
        f"mean control effort {best.mean_control_effort:.4f}"
    )
    print(f"wrote {args.output} and {args.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
