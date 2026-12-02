from __future__ import annotations

import csv
import dataclasses
import importlib.util
import math
import shutil
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from aero_rlmpc.controllers import BaselineGains, MPCConfig, load_mpc_config
from aero_rlmpc.controllers import mpc_tuning as tuning_module
from aero_rlmpc.controllers.mpc_tuning import (
    CANDIDATES,
    SELECTION_RULE,
    MPCTuningResult,
    candidate_configs,
    evaluate_candidate,
    rank_results,
    run_mpc_tuning,
    write_mpc_yaml,
    write_results_csv,
)
from aero_rlmpc.envs import DescentEnv, make_env
from aero_rlmpc.evaluation.rollout import EpisodeResult
from aero_rlmpc.utils import ConfigError

HEADER = (
    "# Provisional normalized toy weights; tuned in simulation only. "
    "See docs/SPECIFICATION.md §5.5.\n"
)


def result(
    successes: int = 5,
    speed: float = 0.05,
    effort: float = 1.0,
    name: str = "a",
    config: MPCConfig | None = None,
    episodes: int = 10,
) -> MPCTuningResult:
    return MPCTuningResult(
        name, MPCConfig() if config is None else config, episodes, successes, speed, effort
    )


@pytest.fixture(scope="module")
def env() -> DescentEnv:
    return make_env("calm_nominal")


@pytest.fixture(scope="module")
def script(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "tune_mpc_script", repo_root / "scripts" / "tune_mpc.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_candidate_sets_are_known_and_valid() -> None:
    assert set(CANDIDATES) == {"sanity", "smoke"}
    for overrides in CANDIDATES.values():
        configs = candidate_configs(overrides)
        assert list(configs) == list(overrides)
        assert all(isinstance(item, MPCConfig) for item in configs.values())
    assert len(CANDIDATES["sanity"]) == 9
    assert candidate_configs(CANDIDATES["sanity"])["initial"] == MPCConfig()
    assert len(CANDIDATES["smoke"]) == 2


def test_candidate_configs_use_the_given_base() -> None:
    base = MPCConfig(horizon=7)
    configs = candidate_configs({"x": {"r": (1.0, 1.0)}, "y": {}}, base)
    assert configs["x"] == dataclasses.replace(base, r=(1.0, 1.0))
    assert configs["y"] == base


def test_candidate_configs_propagate_invalid_values() -> None:
    with pytest.raises(ValueError, match="r must be positive"):
        candidate_configs({"bad": {"r": (0.0, 0.1)}})


def test_tuning_result_properties() -> None:
    item = result(successes=3, speed=0.04, effort=2.0)
    assert item.success_rate == 0.3
    assert item.rank_key == (-0.3, 0.04, 2.0)
    assert result(successes=0, speed=math.nan).rank_key[1] == math.inf


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"config": None}, TypeError, "config"),
        ({"n_episodes": 0}, ValueError, "n_episodes"),
        ({"n_success": -1}, ValueError, "n_success"),
        ({"n_success": 4, "n_episodes": 3}, ValueError, "n_success"),
    ],
)
def test_tuning_result_validation(
    kwargs: dict[str, object], error: type[Exception], message: str
) -> None:
    arguments: dict[str, object] = {
        "name": "a",
        "config": MPCConfig(),
        "n_episodes": 3,
        "n_success": 2,
        "mean_touchdown_speed": 0.05,
        "mean_control_effort": 1.0,
    }
    arguments.update(kwargs)
    with pytest.raises(error, match=message):
        MPCTuningResult(**arguments)  # type: ignore[arg-type]


def test_ranking_prefers_success_then_speed_then_effort() -> None:
    reliable = result(successes=9, speed=0.09, effort=9.0, name="reliable")
    fast = result(successes=8, speed=0.005, effort=9.0, name="fast")
    cheap = result(successes=8, speed=0.0104, effort=0.1, name="cheap")
    frugal = result(successes=8, speed=0.0101, effort=0.05, name="frugal")  # tie at 3 decimals
    none = result(successes=0, speed=math.nan, effort=0.0, name="none")
    assert [item.name for item in rank_results([none, fast, cheap, reliable, frugal])] == [
        "reliable",
        "fast",
        "frugal",
        "cheap",
        "none",
    ]


def test_evaluate_candidate_counts_episodes(env: DescentEnv) -> None:
    config = MPCConfig(horizon=6)
    item = evaluate_candidate(env, BaselineGains(), "short", config, [50000])
    assert item.name == "short"
    assert item.config == config
    assert item.n_episodes == 1
    assert item.n_success in {0, 1}
    assert item.mean_control_effort > 0.0
    if item.n_success:
        assert 0.0 < item.mean_touchdown_speed < 0.1
    else:
        assert math.isnan(item.mean_touchdown_speed)


def test_evaluate_candidate_reports_nan_speed_without_successes(
    env: DescentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = EpisodeResult(50000, None, "timeout", 400, -1.0, (0.0,) * 6, None, 0.5, 0)
    monkeypatch.setattr(tuning_module, "run_episodes", lambda *args, **kwargs: [failed, failed])
    item = evaluate_candidate(env, BaselineGains(), "stuck", MPCConfig(horizon=2), [1, 2])
    assert item.n_episodes == 2
    assert item.n_success == 0
    assert math.isnan(item.mean_touchdown_speed)
    assert item.mean_control_effort == 0.5


def test_evaluate_candidate_requires_seeds(env: DescentEnv) -> None:
    with pytest.raises(ValueError, match="seeds"):
        evaluate_candidate(env, BaselineGains(), "x", MPCConfig(), [])


def test_write_results_csv_round_trips(tmp_path: Path) -> None:
    config = MPCConfig(
        horizon=9, q=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), r=(0.7, 0.8), r_delta=(0.1, 0.2)
    )
    results = [
        result(successes=2, name="low"),
        result(successes=9, name="high", config=config),
        result(successes=0, speed=math.nan, name="none"),
    ]
    path = tmp_path / "nested" / "tuning.csv"
    write_results_csv(path, results)
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["name"] for row in rows] == ["high", "low", "none"]
    assert [row["rank"] for row in rows] == ["1", "2", "3"]
    top = rows[0]
    assert top["horizon"] == "9"
    assert [float(top[key]) for key in ("q_x", "q_z", "q_vx", "q_vz", "q_theta", "q_omega")] == [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
    ]
    assert (float(top["r_throttle"]), float(top["r_torque"])) == (0.7, 0.8)
    assert (float(top["r_delta_throttle"]), float(top["r_delta_torque"])) == (0.1, 0.2)
    assert top["altitude_floor"] == "-0.05"
    assert top["slack_weight"] == "1000.0"
    assert top["success_rate"] == "0.9"
    assert top["n_success"] == "9"
    assert rows[2]["mean_touchdown_speed"] == "nan"


def test_write_mpc_yaml_round_trips(tmp_path: Path) -> None:
    provenance = {"method": "x", "candidates": {"a": {"q": [1.0, 2.0]}}, "date": "2026-12-02"}
    config = dataclasses.replace(
        MPCConfig(horizon=8, q=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)), provenance=provenance
    )
    path = tmp_path / "out" / "mpc.yaml"
    write_mpc_yaml(path, config)
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    assert text.startswith(HEADER)
    loaded = load_mpc_config(path)
    assert loaded == config
    assert loaded.provenance == provenance
    assert yaml.safe_load(text)["mpc"]["provenance"] == provenance


def test_run_mpc_tuning_smoke_writes_outputs(tmp_path: Path, repo_root: Path) -> None:
    output, summary = tmp_path / "mpc.yaml", tmp_path / "tuning.csv"
    best, results = run_mpc_tuning(
        repo_root / "configs", 1, output, summary, candidates="smoke", today="2026-12-02"
    )
    assert results[0] is best
    assert {item.name for item in results} == {"short", "short_stiff"}
    loaded = load_mpc_config(output)
    assert loaded == best.config
    provenance = loaded.provenance
    assert provenance["method"] == "candidate_comparison"
    assert provenance["candidate_set"] == "smoke"
    assert provenance["conditions_split"] == "calm_nominal"
    assert provenance["seed_split"] == "validation"
    assert (provenance["seed_first"], provenance["seed_last"]) == (50000, 50000)
    assert provenance["n_episodes"] == 1
    assert provenance["n_candidates"] == 2
    assert provenance["selection_rule"] == SELECTION_RULE
    assert provenance["selected"] == best.name
    assert provenance["date"] == "2026-12-02"
    assert provenance["candidates"]["short_stiff"]["q"] == [8.0, 1.0, 2.0, 4.0, 4.0, 0.2]
    assert provenance["selected_score"]["success_rate"] == best.success_rate
    with open(summary, encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2


def test_run_mpc_tuning_defaults_to_todays_date(
    tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tuning_module, "CANDIDATES", {"tiny": {"short": {"horizon": 3}}})
    output = tmp_path / "mpc.yaml"
    run_mpc_tuning(repo_root / "configs", 1, output, tmp_path / "t.csv", candidates="tiny")
    stamp = load_mpc_config(output).provenance["date"]
    assert len(stamp) == 10
    assert stamp[4] == stamp[7] == "-"


@pytest.mark.parametrize("episodes", [0, 51])
def test_run_mpc_tuning_rejects_bad_episode_counts(
    tmp_path: Path, repo_root: Path, episodes: int
) -> None:
    with pytest.raises(ValueError, match="episodes"):
        run_mpc_tuning(repo_root / "configs", episodes, tmp_path / "m.yaml", tmp_path / "t.csv")


def test_run_mpc_tuning_rejects_unknown_candidates(tmp_path: Path, repo_root: Path) -> None:
    with pytest.raises(ValueError, match="unknown candidates"):
        run_mpc_tuning(
            repo_root / "configs", 1, tmp_path / "m.yaml", tmp_path / "t.csv", candidates="huge"
        )
    assert not (tmp_path / "m.yaml").exists()


def test_run_mpc_tuning_requires_the_validation_split(tmp_path: Path, repo_root: Path) -> None:
    configs = tmp_path / "configs"
    shutil.copytree(repo_root / "configs", configs)
    splits = configs / "env" / "splits.yaml"
    with open(splits, encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    del document["seed_splits"]["validation"]
    with open(splits, "w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle)
    with pytest.raises(ConfigError, match="validation"):
        run_mpc_tuning(configs, 1, tmp_path / "m.yaml", tmp_path / "t.csv", candidates="smoke")


def test_script_main_smoke(
    script: ModuleType, tmp_path: Path, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output, summary = tmp_path / "mpc.yaml", tmp_path / "results" / "tuning.csv"
    code = script.main(
        [
            "--config-dir",
            str(repo_root / "configs"),
            "--episodes",
            "1",
            "--output",
            str(output),
            "--results",
            str(summary),
            "--candidates",
            "smoke",
        ]
    )
    assert code == 0
    assert isinstance(load_mpc_config(output), MPCConfig)
    with open(summary, encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2
    printed = capsys.readouterr().out
    assert "evaluated 2 candidates" in printed
    assert str(output) in printed


def test_script_rejects_bad_arguments(script: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        script.main(["--episodes", "0", "--output", str(tmp_path / "m.yaml")])
    assert not (tmp_path / "m.yaml").exists()


def test_script_default_paths_point_into_the_repository(
    script: ModuleType, repo_root: Path
) -> None:
    arguments = script.build_parser().parse_args([])
    assert arguments.config_dir == repo_root / "configs"
    assert arguments.output == repo_root / "configs" / "controllers" / "mpc.yaml"
    assert arguments.results == repo_root / "results" / "summaries" / "mpc_tuning.csv"
    assert arguments.episodes == 50
    assert arguments.candidates == "sanity"


def test_shipped_results_agree_with_the_frozen_weights(repo_root: Path) -> None:
    config = load_mpc_config(repo_root / "configs" / "controllers" / "mpc.yaml")
    with open(repo_root / "results" / "summaries" / "mpc_tuning.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    best = rows[0]
    assert best["rank"] == "1"
    assert best["name"] == config.provenance["selected"]
    assert len(rows) == config.provenance["n_candidates"]
    assert {int(row["n_episodes"]) for row in rows} == {config.provenance["n_episodes"]}
    columns = ("q_x", "q_z", "q_vx", "q_vz", "q_theta", "q_omega")
    assert tuple(float(best[key]) for key in columns) == config.q
    assert float(best["altitude_floor"]) == config.altitude_floor
    assert float(best["success_rate"]) == config.provenance["selected_score"]["success_rate"]
