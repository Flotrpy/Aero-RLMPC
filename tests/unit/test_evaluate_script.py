from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from aero_rlmpc.controllers import ResidualConfig
from aero_rlmpc.evaluation.runner import RECORD_COLUMNS, read_records
from aero_rlmpc.training import (
    HybridTrainingConfig,
    PPOTrainingConfig,
    train_hybrid,
    train_ppo,
)


@pytest.fixture(scope="module")
def script(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "evaluate_script", repo_root / "scripts" / "evaluate.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_ppo() -> PPOTrainingConfig:
    return PPOTrainingConfig(
        n_steps=32,
        batch_size=16,
        n_epochs=1,
        net_arch_pi=(8,),
        net_arch_vf=(8,),
        total_timesteps=64,
        checkpoint_freq=32,
        eval_freq=64,
        eval_episodes=1,
        train_split="calm_nominal",
        validation_split="calm_nominal",
    )


@pytest.fixture(scope="module")
def ppo_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("eval_ppo") / "run"
    train_ppo(tiny_ppo(), 5, path)
    return path


@pytest.fixture(scope="module")
def hybrid_run(fast_configs: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("eval_hybrid") / "run"
    train_hybrid(
        HybridTrainingConfig(tiny_ppo(), ResidualConfig(rho_beta=0.3)),
        2,
        path,
        config_dir=fast_configs,
    )
    return path


def run(script: ModuleType, *arguments: object) -> int:
    return script.main([str(item) for item in arguments])


def load(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


@pytest.mark.parametrize("controller", ["baseline", "mpc"])
def test_non_learned_controllers_write_episodes_summary_and_metadata(
    script: ModuleType,
    controller: str,
    fast_configs: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "out" / f"{controller}.csv"
    code = run(
        script,
        "--controller",
        controller,
        "--split",
        "calm_nominal",
        "--episodes",
        2,
        "--output",
        output,
        "--config-dir",
        fast_configs,
    )
    assert code == 0
    frame = read_records(output)
    assert tuple(frame.columns) == RECORD_COLUMNS
    assert list(frame["episode_seed"]) == [500000, 500001]
    assert set(frame["controller"]) == {controller}
    assert frame["training_seed"].isna().all()
    summary = load(output.with_suffix(".summary.json"))
    assert summary["n_episodes"] == 2
    assert summary["success"]["n"] == 2
    assert summary["success"]["estimate"] == frame["success"].mean()
    assert sum(summary["failure_categories"].values()) == 2
    miss = summary["metrics"]["terminal_miss"]
    assert miss["n"] == 2
    assert miss["mean"] == pytest.approx(frame["terminal_miss"].mean())
    assert miss["sd"] == pytest.approx(frame["terminal_miss"].std(ddof=1))
    meta = load(output.with_suffix(".meta.json"))
    assert meta["controller"] == controller
    assert meta["training_seed"] is None
    assert meta["split"] == "calm_nominal"
    assert (meta["n_episodes"], meta["first_episode_seed"], meta["last_episode_seed"]) == (
        2,
        500000,
        500001,
    )
    assert meta["episodes_csv"] == output.name
    assert meta["checkpoint"] is None
    assert meta["run_dir"] is None
    assert meta["config_dir"] == str(fast_configs)
    assert "python" in meta["packages"]
    assert meta["git_commit"] is None or isinstance(meta["git_commit"], str)
    assert meta["wall_seconds"] > 0.0
    assert meta["started_utc"] <= meta["ended_utc"]
    assert f"{controller} on calm_nominal: 2 episodes, success rate" in capsys.readouterr().out


def test_default_output_is_under_the_ignored_raw_results_directory(
    script: ModuleType,
    repo_root: Path,
    fast_configs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert repo_root / "results" / "raw" / "eval" == script.DEFAULT_OUTPUT_DIR
    assert script.DEFAULT_SPLIT == "id_test"
    arguments = script.build_parser().parse_args(["--controller", "mpc"])
    assert (arguments.split, arguments.episodes, arguments.output) == ("id_test", None, None)
    assert arguments.checkpoint == "final"
    monkeypatch.setattr(script, "DEFAULT_OUTPUT_DIR", tmp_path)
    run(
        script,
        "--controller",
        "baseline",
        "--split",
        "calm_nominal",
        "--episodes",
        1,
        "--config-dir",
        fast_configs,
    )
    assert (tmp_path / "baseline_calm_nominal.csv").is_file()
    assert (tmp_path / "baseline_calm_nominal.summary.json").is_file()
    assert (tmp_path / "baseline_calm_nominal.meta.json").is_file()
    summary = load(tmp_path / "baseline_calm_nominal.summary.json")
    assert summary["metrics"]["terminal_miss"]["sd"] is None


def test_default_configs_and_split_are_used_without_options(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "DEFAULT_OUTPUT_DIR", tmp_path)
    assert run(script, "--controller", "baseline", "--episodes", 1) == 0
    frame = read_records(tmp_path / "baseline_id_test.csv")
    assert list(frame["episode_seed"]) == [100000]
    assert load(tmp_path / "baseline_id_test.meta.json")["config_dir"] is None


def test_ppo_run_is_evaluated_with_its_training_seed(
    script: ModuleType, ppo_run: Path, fast_configs: Path, tmp_path: Path
) -> None:
    output = tmp_path / "ppo.csv"
    code = run(
        script,
        "--controller",
        "ppo",
        "--run-dir",
        ppo_run,
        "--split",
        "calm_nominal",
        "--episodes",
        2,
        "--output",
        output,
        "--config-dir",
        fast_configs,
    )
    assert code == 0
    frame = read_records(output)
    assert set(frame["training_seed"]) == {5}
    assert set(frame["controller"]) == {"ppo"}
    meta = load(output.with_suffix(".meta.json"))
    assert (meta["training_seed"], meta["checkpoint"], meta["run_dir"]) == (
        5,
        "final",
        str(ppo_run),
    )


def test_default_output_name_of_a_learned_controller_carries_the_seed(
    script: ModuleType,
    ppo_run: Path,
    fast_configs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(script, "DEFAULT_OUTPUT_DIR", tmp_path)
    run(
        script,
        "--controller",
        "ppo",
        "--run-dir",
        ppo_run,
        "--split",
        "calm_nominal",
        "--episodes",
        1,
        "--checkpoint",
        "latest",
        "--config-dir",
        fast_configs,
    )
    assert (tmp_path / "ppo_seed5_calm_nominal.csv").is_file()
    assert load(tmp_path / "ppo_seed5_calm_nominal.meta.json")["checkpoint"] == "latest"


def test_hybrid_run_reports_compute_and_residual_usage(
    script: ModuleType, hybrid_run: Path, fast_configs: Path, tmp_path: Path
) -> None:
    output = tmp_path / "hybrid.csv"
    code = run(
        script,
        "--controller",
        "hybrid",
        "--run-dir",
        hybrid_run,
        "--split",
        "calm_nominal",
        "--episodes",
        1,
        "--output",
        output,
        "--config-dir",
        fast_configs,
    )
    assert code == 0
    frame = read_records(output)
    assert set(frame["training_seed"]) == {2}
    assert not math.isnan(frame["residual_mean_throttle"].iloc[0])
    assert not math.isnan(frame["solve_time_mean"].iloc[0])


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--controller", "ppo"], "--run-dir is required"),
        (["--controller", "hybrid"], "--run-dir is required"),
        (["--controller", "mpc", "--run-dir", "somewhere"], "--run-dir does not apply"),
        (["--controller", "baseline", "--split", "train"], "cannot be evaluated"),
        (["--controller", "baseline", "--split", "mystery"], "unknown split"),
        (["--controller", "baseline", "--episodes", "0"], "n must lie in"),
        (["--controller", "baseline", "--episodes", "100000"], "n must lie in"),
        (["--controller", "linear"], "invalid choice"),
        ([], "--controller"),
    ],
)
def test_usage_errors(
    script: ModuleType,
    arguments: list[str],
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        script.main(arguments)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_run_directory_problems_are_usage_errors(
    script: ModuleType, ppo_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        script.main(["--controller", "hybrid", "--run-dir", str(ppo_run), "--episodes", "1"])
    assert "holds a 'ppo' controller" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        script.main(["--controller", "ppo", "--run-dir", str(tmp_path), "--episodes", "1"])
    assert "manifest not found" in capsys.readouterr().err


def test_clean_replaces_non_finite_numbers_recursively(script: ModuleType) -> None:
    cleaned = script._clean({"a": math.nan, "b": [1.0, math.inf, (2, -math.inf)], "c": "x", "d": 3})
    assert cleaned == {"a": None, "b": [1.0, None, [2, None]], "c": "x", "d": 3}
