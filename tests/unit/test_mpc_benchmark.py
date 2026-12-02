from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from aero_rlmpc.controllers.mpc_benchmark import (
    platform_info,
    run_mpc_benchmark,
    timing_summary,
    write_benchmark,
)
from aero_rlmpc.utils import ConfigError


@pytest.fixture(scope="module")
def script(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "benchmark_mpc_script", repo_root / "scripts" / "benchmark_mpc.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def result(repo_root: Path) -> dict[str, Any]:
    return run_mpc_benchmark(repo_root / "configs", 1, today="2026-12-02")


def test_timing_summary_statistics() -> None:
    summary = timing_summary([1.0, 2.0, 3.0, 4.0, 100.0])
    assert summary == {"mean": 22.0, "median": 3.0, "p95": pytest.approx(80.8), "max": 100.0}


def test_platform_info_reports_versions() -> None:
    info = platform_info()
    assert info["python"].count(".") == 2
    assert info["platform"]
    assert set(info["packages"]) == {"numpy", "scipy", "cvxpy", "clarabel", "gymnasium"}
    assert all(version for version in info["packages"].values())
    json.dumps(info)


def test_benchmark_reports_timing_and_throughput(result: dict[str, Any]) -> None:
    assert result["controller"] == "mpc_inspired_c2"
    assert result["date"] == "2026-12-02"
    assert result["conditions_split"] == "calm_nominal"
    assert result["seed_split"] == "validation"
    assert (result["seed_first"], result["seed_last"]) == (50000, 50000)
    assert result["episodes"] == 1
    assert result["horizon"] == 20
    assert result["solver"] == "CLARABEL"
    assert sum(result["outcomes"].values()) == 1
    assert sum(result["fallback_counts"].values()) == result["steps"] > 0
    assert sum(result["status_counts"].values()) == result["steps"]
    timing = result["solve_time_seconds"]
    assert 0.0 < timing["median"] <= timing["p95"] <= timing["max"]
    assert timing["mean"] > 0.0
    assert result["env_steps_per_second"] == pytest.approx(
        result["steps"] / result["wall_time_seconds"]
    )
    assert result["platform"]["python"]
    json.dumps(result)


def test_benchmark_defaults_to_todays_date(repo_root: Path) -> None:
    stamp = run_mpc_benchmark(repo_root / "configs", 1)["date"]
    assert len(stamp) == 10
    assert stamp[4] == stamp[7] == "-"


@pytest.mark.parametrize("episodes", [0, 51])
def test_benchmark_rejects_bad_episode_counts(repo_root: Path, episodes: int) -> None:
    with pytest.raises(ValueError, match="episodes"):
        run_mpc_benchmark(repo_root / "configs", episodes)


def test_benchmark_rejects_unknown_seed_splits(repo_root: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no 'nope' seed split"):
        run_mpc_benchmark(repo_root / "configs", 1, seed_split="nope")
    configs = tmp_path / "configs"
    shutil.copytree(repo_root / "configs", configs)
    splits = configs / "env" / "splits.yaml"
    with open(splits, encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    del document["seed_splits"]["validation"]
    with open(splits, "w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle)
    with pytest.raises(ConfigError, match="validation"):
        run_mpc_benchmark(configs, 1)


def test_benchmark_rejects_unknown_condition_splits(repo_root: Path) -> None:
    with pytest.raises(ValueError, match="nope"):
        run_mpc_benchmark(repo_root / "configs", 1, split="nope")


def test_write_benchmark_round_trips(tmp_path: Path, result: dict[str, Any]) -> None:
    path = tmp_path / "nested" / "timing.json"
    write_benchmark(path, result)
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    assert text.endswith("}\n")
    assert json.loads(text) == result


def test_script_main_writes_json(
    script: ModuleType, tmp_path: Path, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out" / "timing.json"
    code = script.main(
        ["--config-dir", str(repo_root / "configs"), "--episodes", "1", "--output", str(output)]
    )
    assert code == 0
    with open(output, encoding="utf-8") as handle:
        document = json.load(handle)
    assert document["episodes"] == 1
    assert document["platform"]["packages"]["cvxpy"]
    printed = capsys.readouterr().out
    assert "env steps/s" in printed
    assert str(output) in printed


def test_script_rejects_bad_arguments(script: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        script.main(["--episodes", "0", "--output", str(tmp_path / "x.json")])
    assert not (tmp_path / "x.json").exists()


def test_script_default_paths_point_into_the_repository(
    script: ModuleType, repo_root: Path
) -> None:
    arguments = script.build_parser().parse_args([])
    assert arguments.config_dir == repo_root / "configs"
    assert arguments.output == repo_root / "results" / "benchmarks" / "mpc_timing.json"
    assert arguments.episodes == 5
    assert arguments.split == "calm_nominal"
    assert arguments.seed_split == "validation"
