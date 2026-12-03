from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aero_rlmpc.experiments import CONTROLLERS, KIND_SENSITIVITY, load_experiment_config
from aero_rlmpc.experiments.runner import (
    STAGES,
    JobOutcome,
    Plan,
    build_plan,
    describe_plan,
    estimate_runtime,
    load_throughput,
    run_experiment,
    select_jobs,
    validate_selection,
)
from aero_rlmpc.utils import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THROUGHPUT = REPO_ROOT / "results" / "benchmarks" / "throughput.json"
RAW_ROOT = REPO_ROOT / "results" / "raw"
SUMMARY_ROOT = REPO_ROOT / "results" / "summaries"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run an experiment from configs/experiments: resumable training, paired evaluation "
            "and a run manifest (docs/SPECIFICATION.md sections 7 to 9). Re-running a command "
            "skips completed jobs and resumes interrupted training."
        )
    )
    parser.add_argument("--config", type=Path, required=True, help="configs/experiments/<x>.yaml")
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument(
        "--controllers", nargs="+", choices=CONTROLLERS, help="run only these controllers"
    )
    parser.add_argument("--seeds", nargs="+", type=int, help="run only these training seeds")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel processes for independent jobs (default 1; use the number of CPU cores)",
    )
    parser.add_argument("--output-root", type=Path, help="default: results/raw/<experiment name>")
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument(
        "--summary-dir",
        type=Path,
        help="analyze stage output (default: results/summaries/<experiment name>)",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        help="sensitivity only: source experiment output root (default: results/raw/<source>)",
    )
    parser.add_argument("--throughput", type=Path, default=DEFAULT_THROUGHPUT)
    parser.add_argument(
        "--dry-run", action="store_true", help="print the plan and runtime estimate, run nothing"
    )
    return parser


def _announce(outcome: JobOutcome) -> None:
    first_line = outcome.detail.splitlines()[0] if outcome.detail else ""
    print(f"[{outcome.status}] {outcome.kind} {outcome.name} {first_line}".rstrip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    try:
        config = load_experiment_config(args.config)
        root = args.output_root or RAW_ROOT / config.name
        source = args.source_root
        if config.kind == KIND_SENSITIVITY and source is None:
            source = RAW_ROOT / config.sensitivity.source  # type: ignore[union-attr]
        plan = build_plan(config, root, args.config_dir, source)
        validate_selection(plan, args.controllers, args.seeds)
        if args.dry_run:
            return _dry_run(plan, args)
        report = run_experiment(
            plan,
            args.stage,
            args.workers,
            controllers=args.controllers,
            seeds=args.seeds,
            on_done=_announce,
            summary_dir=args.summary_dir or SUMMARY_ROOT / config.name,
        )
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        print("interrupted; run the same command again to skip finished jobs and resume the rest")
        return 130
    for item in report.failed:
        print(f"FAILED {item.kind} {item.name}: {item.detail}", file=sys.stderr)
    jobs, failed = len(report.outcomes), len(report.failed)
    print(f"stages {', '.join(report.stages)}: {jobs} job(s), {failed} failed")
    for name, path in report.summaries.items():
        print(f"summary {name}: {path}")
    print(f"manifest {plan.root / 'experiment_manifest.json'}")
    return 1 if report.failed else 0


def _dry_run(plan: Plan, args: argparse.Namespace) -> int:
    train_jobs = select_jobs(plan.train_jobs, args.controllers, args.seeds)
    eval_jobs = select_jobs(plan.eval_jobs, args.controllers, args.seeds)
    throughput = load_throughput(args.throughput)
    counts = sorted({1, args.workers})
    estimates = [estimate_runtime(train_jobs, eval_jobs, throughput, count) for count in counts]
    for line in describe_plan(plan, train_jobs, eval_jobs, estimates, args.throughput, throughput):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
