from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from aero_rlmpc.envs import default_config_dir
from aero_rlmpc.evaluation.runner import ControllerFactory
from aero_rlmpc.experiments import CONTROLLERS, LEARNED_CONTROLLERS
from aero_rlmpc.experiments.analysis import TIERS, load_frames
from aero_rlmpc.experiments.runner import controller_factory, discover_runs
from aero_rlmpc.utils import ConfigError
from aero_rlmpc.visualization import (
    FIGURE_SPECS,
    FORMATS,
    NO_RESULTS_MESSAGE,
    build_figures,
    distribution_groups,
    episode_distribution_figure,
    load_experiment,
    replay_controllers,
    save_animation,
    save_figure,
    time_series_figure,
    trajectory_figure,
    trajectory_stem,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = REPO_ROOT / "results" / "summaries"
FIGURE_ROOT = REPO_ROOT / "figures"
DEFAULT_TRAJECTORY_CONTROLLERS = ("baseline", "mpc")
DISTRIBUTION_METRICS = ("terminal_miss", "terminal_speed", "touchdown_miss", "touchdown_speed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Write the publication figures of an experiment from its committed summary tables "
            "(docs/SPECIFICATION.md sections 9 and 13)."
        )
    )
    parser.add_argument("--experiment", required=True, help="experiment name, e.g. main")
    parser.add_argument(
        "--summary-dir", type=Path, help="default: results/summaries/<experiment name>"
    )
    parser.add_argument("--output-dir", type=Path, help="default: figures/<experiment name>")
    parser.add_argument("--format", nargs="+", choices=FORMATS, default=list(FORMATS))
    parser.add_argument("--condition", help="default: nominal")
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=list(FIGURE_SPECS),
        help="summary-table figures to write (default: all)",
    )
    parser.add_argument(
        "--trajectory-seed",
        nargs="+",
        type=int,
        default=[],
        help="replay these evaluation episode seeds for every controller (needs simulation)",
    )
    parser.add_argument("--trajectory-split", default="id_test", help="split of the replayed seeds")
    parser.add_argument(
        "--trajectory-controllers",
        nargs="+",
        choices=CONTROLLERS,
        default=list(DEFAULT_TRAJECTORY_CONTROLLERS),
        help="learned controllers also need --raw-root",
    )
    parser.add_argument("--animate", action="store_true", help="also save a GIF per replayed seed")
    parser.add_argument("--animation-stride", type=int, default=1, help="steps per GIF frame")
    parser.add_argument(
        "--raw-root",
        type=Path,
        help="results/raw/<experiment>: trained runs for replays and per-episode box plots",
    )
    parser.add_argument(
        "--episode-distributions",
        action="store_true",
        help="also write per-episode box plots from the raw records (needs --raw-root)",
    )
    parser.add_argument("--distribution-split", default="id_test")
    parser.add_argument("--config-dir", type=Path, default=default_config_dir())
    return parser


def write_figures(
    args: argparse.Namespace,
    output: Path,
    tables: dict[str, pd.DataFrame],
    condition: str | None,
) -> list[Path]:
    figures, skipped = build_figures(tables, condition, args.figures)
    written = [
        path
        for name, figure in figures.items()
        for path in save_figure(figure, output / name, args.format)
    ]
    for name, reason in skipped.items():
        print(f"skipped {name}: {reason}")
    return written


def write_distributions(args: argparse.Namespace, output: Path, condition: str) -> list[Path]:
    frames, _ = load_frames(args.raw_root)
    written: list[Path] = []
    for metric in DISTRIBUTION_METRICS:
        groups = distribution_groups(frames, condition, args.distribution_split, metric)
        figure = episode_distribution_figure(groups, metric, args.distribution_split, TIERS[metric])
        stem = output / f"episodes_{metric}_{args.distribution_split}"
        written.extend(save_figure(figure, stem, args.format))
    return written


def replay_factories(
    args: argparse.Namespace,
) -> tuple[dict[str, ControllerFactory], dict[str, int]]:
    factories: dict[str, ControllerFactory] = {}
    training_seeds: dict[str, int] = {}
    for name in args.trajectory_controllers:
        if name not in LEARNED_CONTROLLERS:
            factories[name] = controller_factory(name, None, "final", args.config_dir)
            continue
        runs = {} if args.raw_root is None else discover_runs(args.raw_root, name)
        if not runs:
            print(f"skipped {name} replay: no completed training run under --raw-root")
            continue
        seed = min(runs)
        factories[name] = controller_factory(name, runs[seed], "final", args.config_dir)
        training_seeds[name] = seed
    return factories, training_seeds


def write_trajectories(args: argparse.Namespace, output: Path) -> list[Path]:
    if not args.trajectory_seed:
        return []
    factories, training_seeds = replay_factories(args)
    written: list[Path] = []
    for seed in args.trajectory_seed:
        replays = replay_controllers(
            factories, args.trajectory_split, seed, args.config_dir, training_seeds
        )
        for kind, build in (("xz", trajectory_figure), ("series", time_series_figure)):
            stem = output / trajectory_stem(kind, args.trajectory_split, seed)
            written.extend(save_figure(build(replays), stem, args.format))
        if args.animate:
            stem = output / trajectory_stem("gif", args.trajectory_split, seed)
            written.append(
                save_animation(replays, stem.with_suffix(".gif"), stride=args.animation_stride)
            )
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    directory = args.summary_dir or SUMMARY_ROOT / args.experiment
    if not directory.is_dir():
        parser.error(f"no summaries in {directory}. {NO_RESULTS_MESSAGE}")
    if args.episode_distributions and args.raw_root is None:
        parser.error("--episode-distributions needs --raw-root")
    output = args.output_dir or FIGURE_ROOT / args.experiment
    try:
        data = load_experiment(directory)
        condition = args.condition or data.conditions[0]
        written = write_figures(args, output, dict(data.tables), condition)
        if args.episode_distributions:
            written += write_distributions(args, output, condition)
        written += write_trajectories(args, output)
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
