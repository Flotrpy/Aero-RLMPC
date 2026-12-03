from __future__ import annotations

import math
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from analysis_data import populate

from aero_rlmpc.experiments import SWEEP_FACTORS, experiment_config_from_config
from aero_rlmpc.experiments.analysis import (
    EFFECT_COLUMNS,
    SWEEP_COLUMNS,
    AnalysisSettings,
    analyze_experiment,
    write_table,
)
from aero_rlmpc.experiments.runner import build_plan

SPLITS = {"id_test": 6, "ood_wind": 6, "ood_atmos": 6, "ood_combined": 6}
SEEDS = (0, 1, 2)
SETTINGS = AnalysisSettings(n_bootstrap=50, n_permutations=50)
CONTROLLER_SEEDS = {"baseline": 0, "mpc": 0, "ppo": 3, "hybrid": 3}


def sweep_frame() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for controller, seeds in CONTROLLER_SEEDS.items():
        base = {"controller": controller, "split": "id_test", "n_training_seeds": seeds}
        base.update(n_episodes=6, terminal_miss_mean=0.1, terminal_speed_mean=0.2)
        rows.append(
            {**base, "condition": "nominal", "success_rate": 0.8, "success_change_vs_nominal": 0.0}
        )
        for factor in SWEEP_FACTORS:
            for level, rate in (("0.8", 0.6), ("1.2", 0.7)):
                rows.append(
                    {
                        **base,
                        "condition": f"{factor}={level}",
                        "factor": factor,
                        "level": level,
                        "success_rate": rate,
                        "success_seed_sd": 0.05 if seeds else math.nan,
                        "success_change_vs_nominal": rate - 0.8,
                    }
                )
    return pd.DataFrame(rows, columns=list(SWEEP_COLUMNS))


def effects_frame() -> pd.DataFrame:
    rows = [
        {
            "condition": "rho_beta=0.1",
            "factor": "rho_beta",
            "level": "0.1",
            "controller": "hybrid",
            "split": "id_test",
            "metric": "success",
            "n_training_seeds": 3,
            "n_training_seeds_nominal": 3,
            "n_episodes": 6,
            "procedure": "seed_bootstrap",
            "estimate": -0.1,
            "ci_low": -0.2,
            "ci_high": 0.05,
            "p_value": math.nan,
            "note": "",
        },
        {
            "condition": "horizon=5",
            "factor": "horizon",
            "level": "5",
            "controller": "mpc",
            "split": "id_test",
            "metric": "success",
            "n_training_seeds": 0,
            "n_training_seeds_nominal": 0,
            "n_episodes": 6,
            "procedure": "paired_episodes",
            "estimate": 0.05,
            "ci_low": math.nan,
            "ci_high": math.nan,
            "p_value": math.nan,
            "note": "",
        },
    ]
    return pd.DataFrame(rows, columns=list(EFFECT_COLUMNS))


def build_summary(
    directory: Path,
    raw_root: Path,
    configs: Path,
    experiment_mapping: Callable[..., dict[str, Any]],
) -> Path:
    document = experiment_mapping(
        training__seeds={"start": 0, "count": len(SEEDS)}, evaluation__splits=SPLITS
    )
    plan = build_plan(experiment_config_from_config(document), raw_root, configs)
    populate(raw_root, "nominal", SPLITS, seeds=SEEDS)
    analyze_experiment(plan, directory, SETTINGS)
    write_table(sweep_frame(), directory / "sensitivity_sweeps.csv")
    write_table(effects_frame(), directory / "ablation_effects.csv")
    return directory


def thin_summary(source: Path, target: Path) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    for name in (
        "success_rates",
        "compute",
        "failure_categories",
        "learning_efficiency",
        "hypothesis_tests",
        "sensitivity_sweeps",
        "ablation_effects",
    ):
        shutil.copyfile(source / f"{name}.csv", target / f"{name}.csv")
    descriptive = pd.read_csv(source / "descriptive.csv", encoding="utf-8")
    thin = descriptive[descriptive["metric"] == "success"]
    thin.to_csv(target / "descriptive.csv", index=False, encoding="utf-8")
    return target
