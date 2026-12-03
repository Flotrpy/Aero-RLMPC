from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from aero_rlmpc.evaluation.manifest import read_manifest
from aero_rlmpc.training import (
    CONTROLLER_HYBRID,
    CONTROLLER_PPO,
    CURVE_FILE,
    TrainingResult,
    load_hybrid_config,
    load_hybrid_run_config,
    load_ppo_config,
    load_run_config,
    train_hybrid,
    train_ppo,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "controllers" / "ppo.yaml"
DEFAULT_CONFIGS = {
    CONTROLLER_PPO: DEFAULT_CONFIG,
    CONTROLLER_HYBRID: REPO_ROOT / "configs" / "controllers" / "hybrid.yaml",
}
CONTROLLERS: dict[str, Callable[..., TrainingResult]] = {
    CONTROLLER_PPO: train_ppo,
    CONTROLLER_HYBRID: train_hybrid,
}
CONFIG_LOADERS: dict[str, Callable[..., Any]] = {
    CONTROLLER_PPO: load_ppo_config,
    CONTROLLER_HYBRID: load_hybrid_config,
}
RUN_CONFIG_LOADERS: dict[str, Callable[..., Any]] = {
    CONTROLLER_PPO: load_run_config,
    CONTROLLER_HYBRID: load_hybrid_run_config,
}
_RESUME_IN_PLACE = ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a learned controller and write checkpoints, a learning curve and a run "
            "manifest (docs/SPECIFICATION.md sections 7 and 7.3)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="controller YAML (default: configs/controllers/<controller>.yaml)",
    )
    parser.add_argument("--controller", choices=sorted(CONTROLLERS), default=None)
    parser.add_argument("--seed", type=int, default=None, help="training seed (default 0)")
    parser.add_argument("--run-dir", type=Path, help="default: results/raw/<controller>_seed<seed>")
    parser.add_argument(
        "--resume",
        nargs="?",
        const=_RESUME_IN_PLACE,
        default=None,
        metavar="RUN_DIR",
        help="continue the run in RUN_DIR (or --run-dir) from its latest checkpoint",
    )
    parser.add_argument("--total-timesteps", type=int, help="override training.total_timesteps")
    parser.add_argument("--config-dir", type=Path, help="default: the repository configs")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dotted config override",
    )
    return parser


def _report(result: TrainingResult, controller: str) -> None:
    print(
        f"{controller} seed {result.manifest.training_seed}: {result.steps_completed} steps, "
        f"status {result.manifest.status}, run directory {result.run_dir}"
    )
    with open(result.run_dir / CURVE_FILE, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    last = rows[-1]
    print(
        f"validation at {last['timesteps']} steps: success rate {float(last['success_rate']):.2f}, "
        f"mean return {float(last['mean_return']):.2f}, "
        f"mean episode length {float(last['mean_episode_length']):.0f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    resuming = args.resume is not None
    try:
        if resuming:
            if args.config is not None or args.override or args.total_timesteps is not None:
                parser.error("--resume reads the run's saved configuration; drop config overrides")
            run_dir = Path(args.resume) if args.resume else args.run_dir
            if run_dir is None:
                parser.error("--resume needs a run directory")
            if args.resume and args.run_dir is not None and args.run_dir != run_dir:
                parser.error("--resume and --run-dir name different directories")
            manifest = read_manifest(run_dir)
            for given, stored, name in (
                (args.seed, manifest.training_seed, "seed"),
                (args.controller, manifest.controller, "controller"),
            ):
                if given is not None and given != stored:
                    parser.error(f"run {run_dir} used {name} {stored!r}, not {given!r}")
            seed, controller = manifest.training_seed, manifest.controller
            if controller not in CONTROLLERS:
                parser.error(f"run {run_dir} holds an unsupported controller {controller!r}")
            config = RUN_CONFIG_LOADERS[controller](run_dir)
            config_dir = args.config_dir if args.config_dir is not None else manifest.config_dir
        else:
            seed = 0 if args.seed is None else args.seed
            controller = CONTROLLER_PPO if args.controller is None else args.controller
            run_dir = args.run_dir or REPO_ROOT / "results" / "raw" / f"{controller}_seed{seed}"
            overrides = list(args.override)
            if args.total_timesteps is not None:
                overrides.append(f"ppo.training.total_timesteps={args.total_timesteps}")
            config = CONFIG_LOADERS[controller](
                args.config or DEFAULT_CONFIGS[controller], overrides
            )
            config_dir = args.config_dir or REPO_ROOT / "configs"
        result = CONTROLLERS[controller](
            config, seed, run_dir, config_dir=config_dir, resume=resuming, controller=controller
        )
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        print(f"interrupted; continue with: python scripts/train.py --resume {run_dir}")
        return 130
    _report(result, controller)
    return 0


if __name__ == "__main__":
    sys.exit(main())
