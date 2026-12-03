from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aero_rlmpc.utils import ConfigError
from aero_rlmpc.visualization import NO_RESULTS_MESSAGE, load_experiment
from aero_rlmpc.visualization.html_report import empty_report, render_report

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = REPO_ROOT / "results" / "summaries"
FIGURE_ROOT = REPO_ROOT / "figures"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Write a self-contained static HTML report of an experiment from its committed "
            "summary tables and figures (docs/SPECIFICATION.md section 13)."
        )
    )
    parser.add_argument("--experiment", required=True, help="experiment name, e.g. main")
    parser.add_argument(
        "--summary-dir", type=Path, help="default: results/summaries/<experiment name>"
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        help="replayed trajectory figures to embed (default: figures/<experiment name>)",
    )
    parser.add_argument(
        "--output", type=Path, help="default: figures/<experiment name>/report.html"
    )
    parser.add_argument("--condition", help="default: nominal")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    directory = args.summary_dir or SUMMARY_ROOT / args.experiment
    figure_dir = args.figure_dir or FIGURE_ROOT / args.experiment
    output = args.output or figure_dir / "report.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not directory.is_dir():
        output.write_text(empty_report(), encoding="utf-8", newline="\n")
        print(NO_RESULTS_MESSAGE)
        print(output)
        return 0
    try:
        data = load_experiment(directory)
        condition = args.condition or data.conditions[0]
        if condition not in data.conditions:
            raise ConfigError(f"unknown condition {condition!r}; expected one of {data.conditions}")
        text = render_report(data, condition, figure_dir)
    except (ConfigError, ValueError) as exc:
        parser.error(str(exc))
    output.write_text(text, encoding="utf-8", newline="\n")
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
