from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aero_rlmpc.controllers.mpc_tuning import CANDIDATES, run_mpc_tuning

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare a small set of MPC weight candidates for C2 on calm, nominal conditions "
            "using the validation seed range (docs/SPECIFICATION.md section 5.5 and 8.5)."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "configs" / "controllers" / "mpc.yaml"
    )
    parser.add_argument(
        "--results", type=Path, default=REPO_ROOT / "results" / "summaries" / "mpc_tuning.csv"
    )
    parser.add_argument("--candidates", choices=sorted(CANDIDATES), default="sanity")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        best, results = run_mpc_tuning(
            args.config_dir, args.episodes, args.output, args.results, args.candidates
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(
        f"evaluated {len(results)} candidates; selected {best.name!r} with success rate "
        f"{best.success_rate:.3f}, mean touchdown speed {best.mean_touchdown_speed:.4f}, "
        f"mean control effort {best.mean_control_effort:.4f}"
    )
    print(f"wrote {args.output} and {args.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
