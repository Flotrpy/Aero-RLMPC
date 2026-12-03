from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aero_rlmpc.evaluation.statistics import N_BOOTSTRAP, N_PERMUTATIONS
from aero_rlmpc.experiments import KIND_SENSITIVITY, load_experiment_config
from aero_rlmpc.experiments.analysis import AnalysisSettings, analyze_experiment
from aero_rlmpc.experiments.runner import build_plan
from aero_rlmpc.utils import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "results" / "raw"
SUMMARY_ROOT = REPO_ROOT / "results" / "summaries"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze the per-episode results of an experiment and write summary tables, "
            "hypothesis tests and a report (docs/SPECIFICATION.md section 9)."
        )
    )
    parser.add_argument("--config", type=Path, required=True, help="configs/experiments/<x>.yaml")
    parser.add_argument("--output-root", type=Path, help="default: results/raw/<experiment name>")
    parser.add_argument(
        "--summary-dir", type=Path, help="default: results/summaries/<experiment name>"
    )
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument(
        "--source-root",
        type=Path,
        help="sensitivity only: source experiment output root (default: results/raw/<source>)",
    )
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_experiment_config(args.config)
        source = args.source_root
        if config.kind == KIND_SENSITIVITY and source is None:
            source = RAW_ROOT / config.sensitivity.source  # type: ignore[union-attr]
        plan = build_plan(
            config, args.output_root or RAW_ROOT / config.name, args.config_dir, source
        )
        settings = AnalysisSettings(args.n_bootstrap, args.n_permutations)
        summary_dir = args.summary_dir or SUMMARY_ROOT / config.name
        written = analyze_experiment(plan, summary_dir, settings)
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    for name, path in written.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
