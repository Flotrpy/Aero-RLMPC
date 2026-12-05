"""Tiny end-to-end pipeline: environment, C1 and C2 rollouts, records, analysis, figures, report.

It runs the same entry points a real experiment uses, with a shortened horizon and a handful of
episodes, so it checks that the stages fit together rather than any result.
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

from aero_rlmpc.evaluation.runner import read_records
from aero_rlmpc.experiments import experiment_config_from_config
from aero_rlmpc.experiments.analysis import AnalysisSettings
from aero_rlmpc.experiments.layout import EVALUATION_DIR, EXPERIMENT_MANIFEST
from aero_rlmpc.experiments.runner import JOB_COMPLETED, build_plan, run_experiment

SPLITS = {"id_test": 2, "ood_wind": 2, "calm_nominal": 2}
CONTROLLERS = ["baseline", "mpc"]
FIRST_ID_TEST_SEED = 100_000


def load_script(repo_root: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"smoke_{name}", repo_root / "scripts" / name)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pipeline(
    fast_configs: Path,
    experiment_mapping: Callable[..., dict[str, Any]],
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("pipeline")
    document = experiment_mapping(controllers=CONTROLLERS, evaluation__splits=SPLITS)
    plan = build_plan(experiment_config_from_config(document), root / "raw", fast_configs)
    report = run_experiment(
        plan, "all", summary_dir=root / "summary", settings=AnalysisSettings(50, 50)
    )
    assert report.stages == ("train", "evaluate", "analyze")
    assert [outcome.status for outcome in report.outcomes] == [JOB_COMPLETED] * len(CONTROLLERS)
    return {"raw": root / "raw", "summary": root / "summary", "root": root}


def test_evaluation_writes_paired_records_for_both_controllers(pipeline: dict[str, Path]) -> None:
    folder = pipeline["raw"] / EVALUATION_DIR / "nominal"
    for split, episodes in SPLITS.items():
        frames = {name: read_records(folder / f"{name}_{split}.csv") for name in CONTROLLERS}
        assert all(len(frame) == episodes for frame in frames.values())
        seeds = [list(frame["episode_seed"]) for frame in frames.values()]
        assert seeds[0] == seeds[1]
        assert list(frames["baseline"]["wind_level"]) == list(frames["mpc"]["wind_level"])
        assert frames["baseline"]["solve_time_mean"].isna().all()
        assert (frames["mpc"]["solve_time_mean"] > 0.0).all()
    manifest = json.loads((pipeline["raw"] / EXPERIMENT_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["experiment"]["name"] == "tiny"


def test_analysis_tables_cover_every_controller_and_split(pipeline: dict[str, Path]) -> None:
    summary = pipeline["summary"]
    rates = pd.read_csv(summary / "success_rates.csv", encoding="utf-8")
    assert set(rates["controller"]) == set(CONTROLLERS)
    assert set(rates["split"]) == set(SPLITS)
    assert rates["rate"].between(0.0, 1.0).all()
    assert (rates["wilson_low"] <= rates["rate"]).all()
    assert (rates["rate"] <= rates["wilson_high"]).all()
    assert (rates["n_episodes"] == rates["split"].map(SPLITS)).all()
    assert (summary / "report.md").read_text(encoding="utf-8").strip()
    assert (summary / "environment.json").is_file()


def test_figures_and_report_are_generated_from_the_summaries(
    repo_root: Path, fast_configs: Path, pipeline: dict[str, Path]
) -> None:
    figures = pipeline["root"] / "figures"
    status = load_script(repo_root, "make_figures.py").main(
        [
            "--experiment",
            "tiny",
            "--summary-dir",
            str(pipeline["summary"]),
            "--output-dir",
            str(figures),
            "--format",
            "png",
            "--trajectory-seed",
            str(FIRST_ID_TEST_SEED),
            "--config-dir",
            str(fast_configs),
        ]
    )
    assert status == 0
    names = {path.name for path in figures.iterdir()}
    assert f"trajectory_xz_id_test_seed{FIRST_ID_TEST_SEED}.png" in names
    assert "success_rates.png" in names
    assert all((figures / name).stat().st_size > 0 for name in names)
    report = pipeline["root"] / "report.html"
    status = load_script(repo_root, "make_report.py").main(
        [
            "--experiment",
            "tiny",
            "--summary-dir",
            str(pipeline["summary"]),
            "--figure-dir",
            str(figures),
            "--output",
            str(report),
        ]
    )
    text = report.read_text(encoding="utf-8")
    assert status == 0
    assert text.startswith("<!doctype html>")
    assert "Controller comparison" in text
    assert f"episode seed {FIRST_ID_TEST_SEED}" in text
