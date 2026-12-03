from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from aero_rlmpc.controllers import (
    BaselineController,
    Controller,
    load_baseline_gains,
    load_mpc_controller,
)
from aero_rlmpc.dynamics import load_vehicle_params
from aero_rlmpc.envs import default_config_dir, load_env_config
from aero_rlmpc.evaluation.manifest import (
    cpu_info,
    git_commit,
    git_dirty,
    package_versions,
    read_manifest,
    timestamps,
)
from aero_rlmpc.evaluation.runner import (
    ControllerFactory,
    EvaluationSpec,
    evaluate,
    records_to_frame,
    split_seeds,
    write_records,
)
from aero_rlmpc.evaluation.statistics import describe, wilson_interval

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "raw" / "eval"
DEFAULT_SPLIT = "id_test"
LEARNED = ("ppo", "hybrid")
CONTROLLERS = ("baseline", "mpc", *LEARNED)
SOURCES = ("final", "latest")
PRIMARY_METRICS = (
    "terminal_miss",
    "terminal_speed",
    "rms_position_error",
    "rms_velocity_error",
    "control_effort",
    "control_smoothness",
    "soft_violation_fraction",
    "step_time_mean",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one controller on a held-out seed range and write per-episode metrics, "
            "a summary and provenance metadata (docs/SPECIFICATION.md sections 8 and 9)."
        )
    )
    parser.add_argument("--controller", choices=CONTROLLERS, required=True)
    parser.add_argument("--run-dir", type=Path, help="training run directory (ppo and hybrid)")
    parser.add_argument("--checkpoint", choices=SOURCES, default="final")
    parser.add_argument("--split", default=DEFAULT_SPLIT, help=f"default: {DEFAULT_SPLIT}")
    parser.add_argument("--episodes", type=int, help="evaluate the first N seeds of the split")
    parser.add_argument(
        "--output",
        type=Path,
        help="episode CSV (default: results/raw/eval/<controller>[_seed<k>]_<split>.csv)",
    )
    parser.add_argument("--config-dir", type=Path, help="default: the repository configs")
    return parser


def build_factory(
    controller: str, run_dir: Path | None, checkpoint: str, config_dir: Path | None
) -> ControllerFactory:
    root = default_config_dir() if config_dir is None else config_dir

    def baseline() -> Controller:
        return BaselineController.from_config(
            load_baseline_gains(root / "controllers" / "baseline.yaml"),
            load_env_config(root / "env" / "default.yaml"),
            load_vehicle_params(root / "env" / "vehicle.yaml"),
        )

    def mpc() -> Controller:
        return load_mpc_controller(root)

    def ppo() -> Controller:
        from aero_rlmpc.controllers.ppo import PPOController

        return PPOController.from_run_dir(run_dir, checkpoint)  # type: ignore[arg-type]

    def hybrid() -> Controller:
        from aero_rlmpc.controllers.hybrid import HybridController

        return HybridController.from_run_dir(
            run_dir,  # type: ignore[arg-type]
            checkpoint,
            config_dir=config_dir,
        )

    return {"baseline": baseline, "mpc": mpc, "ppo": ppo, "hybrid": hybrid}[controller]


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(item) for item in value]
    return value


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    successes = int(frame["success"].sum())
    metrics: dict[str, Any] = {}
    for name in PRIMARY_METRICS:
        values = frame[name].dropna()
        if len(values):
            summary = describe(values.to_numpy())
            metrics[name] = {"n": summary.n, "mean": summary.mean, "sd": summary.sd}
    return _clean(
        {
            "n_episodes": len(frame),
            "success": wilson_interval(successes, len(frame)).to_dict(),
            "failure_categories": {
                str(key): int(count)
                for key, count in frame["failure_category"].value_counts().items()
            },
            "metrics": metrics,
        }
    )


def _write_json(path: Path, document: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as stream:
        json.dump(_clean(document), stream, indent=2, allow_nan=False)
        stream.write("\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    learned = args.controller in LEARNED
    if learned and args.run_dir is None:
        parser.error(f"--run-dir is required for the {args.controller} controller")
    if not learned and args.run_dir is not None:
        parser.error(f"--run-dir does not apply to the {args.controller} controller")
    started_utc, started_local = timestamps()
    began = time.perf_counter()
    try:
        seeds = split_seeds(args.split, args.episodes, args.config_dir)
        training_seed = None
        if learned:
            manifest = read_manifest(args.run_dir)
            if manifest.controller != args.controller:
                parser.error(f"run {args.run_dir} holds a {manifest.controller!r} controller")
            training_seed = manifest.training_seed
        spec = EvaluationSpec(args.controller, args.split, seeds, training_seed)
        factory = build_factory(args.controller, args.run_dir, args.checkpoint, args.config_dir)
        frame = records_to_frame(evaluate(factory, spec, args.config_dir))
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    stem = args.controller if training_seed is None else f"{args.controller}_seed{training_seed}"
    output = args.output or DEFAULT_OUTPUT_DIR / f"{stem}_{args.split}.csv"
    write_records(frame, output)
    summary = summarize(frame)
    ended_utc, ended_local = timestamps()
    _write_json(output.with_suffix(".summary.json"), summary)
    _write_json(
        output.with_suffix(".meta.json"),
        {
            "controller": args.controller,
            "training_seed": training_seed,
            "split": args.split,
            "n_episodes": len(frame),
            "first_episode_seed": seeds[0],
            "last_episode_seed": seeds[-1],
            "checkpoint": args.checkpoint if learned else None,
            "run_dir": None if args.run_dir is None else str(args.run_dir),
            "config_dir": None if args.config_dir is None else str(args.config_dir),
            "git_commit": git_commit(),
            "git_dirty": git_dirty(),
            "packages": package_versions(),
            "cpu": cpu_info(),
            "started_utc": started_utc,
            "started_local": started_local,
            "ended_utc": ended_utc,
            "ended_local": ended_local,
            "wall_seconds": time.perf_counter() - began,
            "episodes_csv": output.name,
        },
    )
    success = summary["success"]
    print(
        f"{stem} on {args.split}: {len(frame)} episodes, success rate {success['estimate']:.3f} "
        f"(Wilson 95% CI {success['low']:.3f} to {success['high']:.3f}); wrote {output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
