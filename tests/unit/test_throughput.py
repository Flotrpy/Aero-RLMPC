from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from aero_rlmpc.envs import make_env
from aero_rlmpc.training import PPOTrainingConfig, ppo_config_to_mapping, throughput
from aero_rlmpc.training.throughput import (
    estimate_hours,
    measure_baseline_throughput,
    measure_ppo_throughput,
    measure_rollout_throughput,
    run_throughput_benchmark,
    runtime_estimates,
)
from aero_rlmpc.utils import ConfigError


@pytest.fixture(scope="module")
def script(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "benchmark_throughput_script", repo_root / "scripts" / "benchmark_throughput.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_mpc(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    def fake(config_dir: Any, episodes: int, today: str | None = None) -> dict[str, Any]:
        calls.append((Path(config_dir), episodes, today))
        return {"steps": 100, "env_steps_per_second": 200.0, "controller": "mpc_inspired_c2"}

    monkeypatch.setattr(throughput, "run_mpc_benchmark", fake)
    return calls


def test_estimate_hours_follows_the_specification_formula() -> None:
    assert estimate_hours(1_000_000, 10, 1000.0) == pytest.approx(10_000_000 / 1000 / 3600)
    assert estimate_hours(1_000_000, 10, 1000.0, workers=4) == pytest.approx(
        estimate_hours(1_000_000, 10, 1000.0) / 4
    )
    assert estimate_hours(500, 2, 1.0, conditions=6) == pytest.approx(500 * 2 * 6 / 3600)
    assert estimate_hours(3600, 1, 1.0) == 1.0
    assert estimate_hours(3600, 1, 0.5) == 2.0


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"steps": 0}, "steps"),
        ({"seeds": 0}, "seeds"),
        ({"workers": 0}, "workers"),
        ({"conditions": 0}, "conditions"),
        ({"steps": True}, "steps"),
        ({"seeds": 1.5}, "seeds"),
        ({"steps_per_second": 0.0}, "steps_per_second"),
        ({"steps_per_second": -1.0}, "steps_per_second"),
        ({"steps_per_second": float("inf")}, "steps_per_second"),
        ({"steps_per_second": float("nan")}, "steps_per_second"),
        ({"steps_per_second": "fast"}, "steps_per_second"),
        ({"steps_per_second": True}, "steps_per_second"),
    ],
)
def test_estimate_hours_validates_arguments(kwargs: dict[str, Any], name: str) -> None:
    arguments: dict[str, Any] = {"steps": 10, "seeds": 1, "steps_per_second": 1.0, **kwargs}
    with pytest.raises(ValueError, match=name):
        estimate_hours(**arguments)


def test_runtime_estimates_cover_target_and_fallbacks() -> None:
    rows = {row["name"]: row for row in runtime_estimates(1000.0, 250.0, workers=2)}
    assert set(rows) == {"target", "fallback_steps", "fallback_seeds", "fallback_both"}
    target = rows["target"]
    assert (target["steps"], target["seeds"], target["workers"]) == (1_000_000, 10, 2)
    assert target["c3_hours"] == pytest.approx(10_000_000 / (1000 * 2) / 3600)
    assert target["c4_hours_lower_bound"] == pytest.approx(10_000_000 / (250 * 2) / 3600)
    assert (rows["fallback_steps"]["steps"], rows["fallback_steps"]["seeds"]) == (500_000, 10)
    assert (rows["fallback_seeds"]["steps"], rows["fallback_seeds"]["seeds"]) == (1_000_000, 5)
    assert rows["fallback_both"]["c3_hours"] == pytest.approx(target["c3_hours"] / 4)


def test_rollout_throughput_counts_steps_and_outcomes() -> None:
    from aero_rlmpc.controllers import BaselineController, BaselineGains

    env = make_env("calm_nominal")
    controller = BaselineController.from_config(BaselineGains(), env.config)
    result = measure_rollout_throughput(env, controller, (50_000, 50_001))
    assert result["episodes"] == 2
    assert result["steps"] > 0
    assert sum(result["outcomes"].values()) == 2
    assert result["env_steps_per_second"] == pytest.approx(
        result["steps"] / result["wall_time_seconds"]
    )


def test_baseline_throughput_uses_validation_seeds(repo_root: Path) -> None:
    result = measure_baseline_throughput(repo_root / "configs", 2)
    assert result["controller"] == "baseline_c1"
    assert result["conditions_split"] == "calm_nominal"
    assert (result["seed_first"], result["seed_last"]) == (50_000, 50_001)
    assert result["outcomes"] == {"success": 2}
    assert measure_baseline_throughput(episodes=1)["episodes"] == 1
    with pytest.raises(ConfigError, match="episodes"):
        measure_baseline_throughput(repo_root / "configs", 0)


def test_ppo_throughput_runs_a_short_training(tiny_config: PPOTrainingConfig) -> None:
    result = measure_ppo_throughput(tiny_config, steps=64)
    assert result["controller"] == "ppo_c3"
    assert result["requested_steps"] == 64
    assert result["steps"] == 64
    assert result["env_steps_per_second"] == pytest.approx(64 / result["wall_time_seconds"])
    assert result["device"] == "cpu"
    assert (result["n_envs"], result["vec_env"], result["torch_threads"]) == (1, "dummy", 1)
    with pytest.raises(ValueError, match="steps"):
        measure_ppo_throughput(tiny_config, steps=0)


def test_full_benchmark_assembles_all_sections(
    tiny_config: PPOTrainingConfig, repo_root: Path, fake_mpc: list[tuple[Any, ...]]
) -> None:
    result = run_throughput_benchmark(
        tiny_config,
        repo_root / "configs",
        episodes=1,
        train_steps=32,
        workers=2,
        today="2026-12-02",
    )
    assert fake_mpc == [(repo_root / "configs", 1, "2026-12-02")]
    assert result["date"] == "2026-12-02"
    assert result["c1"]["controller"] == "baseline_c1"
    assert result["c2"]["env_steps_per_second"] == 200.0
    assert result["c3"]["controller"] == "ppo_c3"
    estimates = {row["name"]: row for row in result["estimates"]}
    assert estimates["target"]["c4_hours_lower_bound"] == pytest.approx(
        estimate_hours(1_000_000, 10, 200.0, workers=2)
    )
    assert estimates["target"]["c3_hours"] == pytest.approx(
        estimate_hours(1_000_000, 10, result["c3"]["env_steps_per_second"], workers=2)
    )
    platform = result["platform"]
    assert platform["packages"]["stable-baselines3"]
    assert platform["cpu"]["cpu_count"]
    assert platform["device"] == "cpu"
    assert "lower bound" in result["estimates_note"]
    json.dumps(result)


def test_benchmark_defaults_to_todays_date(
    tiny_config: PPOTrainingConfig, fake_mpc: list[tuple[Any, ...]]
) -> None:
    result = run_throughput_benchmark(tiny_config, episodes=1, train_steps=32)
    assert fake_mpc[0][2] is None
    assert result["date"][4] == result["date"][7] == "-"


def test_script_writes_json_and_prints_estimates(
    script: ModuleType,
    tiny_config: PPOTrainingConfig,
    tmp_path: Path,
    fake_mpc: list[tuple[Any, ...]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "ppo.yaml"
    config.write_text(yaml.safe_dump({"ppo": ppo_config_to_mapping(tiny_config)}), encoding="utf-8")
    output = tmp_path / "out" / "throughput.json"
    code = script.main(
        [
            "--config",
            str(config),
            "--episodes",
            "1",
            "--train-steps",
            "32",
            "--workers",
            "2",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    with open(output, encoding="utf-8") as handle:
        document = json.load(handle)
    assert set(document) >= {"c1", "c2", "c3", "estimates", "platform", "date"}
    assert document["estimates"][0]["workers"] == 2
    printed = capsys.readouterr().out
    assert "C1:" in printed
    assert "C3:" in printed
    assert "target: C3" in printed
    assert str(output) in printed


def test_script_rejects_bad_arguments(
    script: ModuleType, tmp_path: Path, fake_mpc: list[tuple[Any, ...]]
) -> None:
    with pytest.raises(SystemExit):
        script.main(["--episodes", "0", "--output", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit):
        script.main(["--train-steps", "0", "--output", str(tmp_path / "x.json")])
    assert not (tmp_path / "x.json").exists()


def test_script_default_paths_point_into_the_repository(
    script: ModuleType, repo_root: Path
) -> None:
    arguments = script.build_parser().parse_args([])
    assert arguments.config == repo_root / "configs" / "controllers" / "ppo.yaml"
    assert arguments.config_dir == repo_root / "configs"
    assert arguments.output == repo_root / "results" / "benchmarks" / "throughput.json"
    assert (arguments.episodes, arguments.train_steps, arguments.workers) == (5, 4096, 1)
