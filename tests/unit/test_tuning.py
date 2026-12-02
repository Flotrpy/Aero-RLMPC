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

from aero_rlmpc.controllers import BaselineGains, load_baseline_gains
from aero_rlmpc.controllers.tuning import (
    GRIDS,
    SELECTION_RULE,
    TuningResult,
    evaluate_gains,
    expand_grid,
    grid_search,
    rank_results,
    run_tuning,
    select_best,
    write_gains_yaml,
    write_results_csv,
)
from aero_rlmpc.dynamics import VehicleParams
from aero_rlmpc.envs import DescentEnv, make_env
from aero_rlmpc.utils import ConfigError

HEADER = (
    "# Provisional normalized toy gains; tuned in simulation only. "
    "See docs/SPECIFICATION.md §6.1.\n"
)
VALIDATION_FIRST = 50000


def result(
    successes: int = 5,
    speed: float = 0.05,
    effort: float = 1.0,
    gains: BaselineGains | None = None,
    episodes: int = 10,
) -> TuningResult:
    return TuningResult(
        BaselineGains() if gains is None else gains, episodes, successes, speed, effort
    )


@pytest.fixture(scope="module")
def env() -> DescentEnv:
    return make_env("calm_nominal")


@pytest.fixture(scope="module")
def script(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "tune_baseline_script", repo_root / "scripts" / "tune_baseline.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_grids_are_known_and_valid() -> None:
    assert set(GRIDS) == {"coarse", "smoke"}
    for axes in GRIDS.values():
        assert all(isinstance(point, BaselineGains) for point in expand_grid(axes))
    assert len(expand_grid(GRIDS["smoke"])) == 4
    assert len(expand_grid(GRIDS["coarse"])) == 36


def test_expand_grid_is_the_ordered_cartesian_product() -> None:
    points = expand_grid({"kp_x": (0.1, 0.2), "kd_x": (1.0, 2.0, 3.0)})
    assert [(item.kp_x, item.kd_x) for item in points] == [
        (0.1, 1.0),
        (0.1, 2.0),
        (0.1, 3.0),
        (0.2, 1.0),
        (0.2, 2.0),
        (0.2, 3.0),
    ]
    assert all(item.kp_v == BaselineGains().kp_v for item in points)


def test_expand_grid_uses_the_given_base() -> None:
    base = BaselineGains(kp_theta=11.0)
    points = expand_grid({"kp_x": (0.1,)}, base)
    assert points == [dataclasses.replace(base, kp_x=0.1)]


def test_expand_grid_without_axes_is_the_base() -> None:
    assert expand_grid({}) == [BaselineGains()]


def test_expand_grid_rejects_unknown_and_empty_axes() -> None:
    with pytest.raises(ValueError, match="unknown gain names"):
        expand_grid({"kq_x": (1.0,)})
    with pytest.raises(ValueError, match="must not be empty"):
        expand_grid({"kp_x": ()})


def test_expand_grid_propagates_invalid_gain_values() -> None:
    with pytest.raises(ValueError, match="kp_x"):
        expand_grid({"kp_x": (-1.0,)})


def test_tuning_result_properties() -> None:
    item = result(successes=3, speed=0.04, effort=2.0)
    assert item.success_rate == 0.3
    assert item.rank_key == (-0.3, 0.04, 2.0)
    assert result(successes=0, speed=math.nan).rank_key[1] == math.inf


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"gains": None}, TypeError, "gains"),
        ({"n_episodes": 0}, ValueError, "n_episodes"),
        ({"n_success": -1}, ValueError, "n_success"),
        ({"n_success": 4, "n_episodes": 3}, ValueError, "n_success"),
    ],
)
def test_tuning_result_validation(
    kwargs: dict[str, object], error: type[Exception], message: str
) -> None:
    arguments: dict[str, object] = {
        "gains": BaselineGains(),
        "n_episodes": 3,
        "n_success": 2,
        "mean_touchdown_speed": 0.05,
        "mean_control_effort": 1.0,
    }
    arguments.update(kwargs)
    with pytest.raises(error, match=message):
        TuningResult(**arguments)  # type: ignore[arg-type]


def test_success_rate_is_the_primary_criterion() -> None:
    worse = result(successes=8, speed=0.01, effort=0.1, gains=BaselineGains(kp_x=0.1))
    better = result(successes=9, speed=0.09, effort=9.0, gains=BaselineGains(kp_x=0.2))
    assert rank_results([worse, better]) == [better, worse]
    assert select_best([worse, better]) is better


def test_touchdown_speed_breaks_success_ties() -> None:
    slow = result(speed=0.04, effort=9.0, gains=BaselineGains(kp_x=0.1))
    fast = result(speed=0.06, effort=0.1, gains=BaselineGains(kp_x=0.2))
    assert rank_results([fast, slow]) == [slow, fast]


def test_touchdown_speed_differences_below_resolution_are_ties() -> None:
    cheap = result(speed=0.03934, effort=0.4, gains=BaselineGains(kp_x=0.1))
    costly = result(speed=0.03931, effort=0.9, gains=BaselineGains(kp_x=0.2))
    assert select_best([costly, cheap]) is cheap


def test_control_effort_breaks_remaining_ties() -> None:
    cheap = result(effort=1.0, gains=BaselineGains(kp_x=0.1))
    costly = result(effort=2.0, gains=BaselineGains(kp_x=0.2))
    assert select_best([costly, cheap]) is cheap


def test_no_success_means_worst_speed_tie_break() -> None:
    none = result(successes=0, speed=math.nan, effort=0.1, gains=BaselineGains(kp_x=0.1))
    other = result(successes=0, speed=0.5, effort=9.0, gains=BaselineGains(kp_x=0.2))
    assert rank_results([none, other]) == [other, none]


def test_full_ties_keep_grid_order() -> None:
    first = result(gains=BaselineGains(kp_x=0.1))
    second = result(gains=BaselineGains(kp_x=0.2))
    assert rank_results([first, second]) == [first, second]
    assert rank_results([second, first]) == [second, first]


def test_select_best_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="results"):
        select_best([])


def test_evaluate_gains_counts_episodes(env: DescentEnv) -> None:
    item = evaluate_gains(env, VehicleParams(), BaselineGains(), [VALIDATION_FIRST, 50001])
    assert item.n_episodes == 2
    assert item.n_success == 2
    assert item.success_rate == 1.0
    assert 0.0 < item.mean_touchdown_speed < 0.1
    assert item.mean_control_effort > 0.0
    assert item.gains == BaselineGains()


def test_evaluate_gains_reports_nan_speed_without_successes(env: DescentEnv) -> None:
    broken = BaselineGains(kp_theta=0.0, kd_theta=0.0)
    item = evaluate_gains(env, VehicleParams(), broken, [VALIDATION_FIRST])
    assert item.n_success == 0
    assert math.isnan(item.mean_touchdown_speed)
    assert item.rank_key[1] == math.inf


def test_evaluate_gains_requires_seeds(env: DescentEnv) -> None:
    with pytest.raises(ValueError, match="seeds"):
        evaluate_gains(env, VehicleParams(), BaselineGains(), [])


def test_grid_search_returns_ranked_results(env: DescentEnv) -> None:
    results = grid_search(env, VehicleParams(), GRIDS["smoke"], [VALIDATION_FIRST, 50001])
    assert len(results) == 4
    assert results == rank_results(results)
    assert {item.gains.kp_x for item in results} == {0.3, 0.4}
    assert all(item.n_episodes == 2 for item in results)
    assert results[0].rank_key <= results[-1].rank_key


def test_write_results_csv_round_trips(tmp_path: Path) -> None:
    results = [
        result(successes=2, gains=BaselineGains(kp_x=0.1)),
        result(successes=9, gains=BaselineGains(kp_x=0.2)),
        result(successes=0, speed=math.nan, gains=BaselineGains(kp_x=0.3)),
    ]
    path = tmp_path / "nested" / "grid.csv"
    write_results_csv(path, results)
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["rank"] for row in rows] == ["1", "2", "3"]
    assert [float(row["kp_x"]) for row in rows] == [0.2, 0.1, 0.3]
    assert rows[0]["success_rate"] == "0.9"
    assert rows[0]["n_success"] == "9"
    assert rows[0]["n_episodes"] == "10"
    assert rows[2]["mean_touchdown_speed"] == "nan"
    assert set(rows[0]) >= {item.name for item in dataclasses.fields(BaselineGains)}


def test_write_gains_yaml_round_trips(tmp_path: Path) -> None:
    gains = BaselineGains(kp_x=0.35, kd_x=1.1)
    provenance = {"method": "grid_search", "grid": {"kp_x": [0.3, 0.4]}, "date": "2026-12-02"}
    path = tmp_path / "out" / "baseline.yaml"
    write_gains_yaml(path, gains, provenance)
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    assert text.startswith(HEADER)
    assert load_baseline_gains(path) == gains
    assert yaml.safe_load(text)["baseline"]["provenance"] == provenance


def test_run_tuning_smoke_writes_outputs(tmp_path: Path, repo_root: Path) -> None:
    output, summary = tmp_path / "baseline.yaml", tmp_path / "grid.csv"
    best, results = run_tuning(
        repo_root / "configs", 2, output, summary, grid="smoke", today="2026-12-02"
    )
    assert results[0] is best
    assert len(results) == 4
    assert load_baseline_gains(output) == best.gains
    with open(output, encoding="utf-8") as handle:
        provenance = yaml.safe_load(handle)["baseline"]["provenance"]
    assert provenance["method"] == "grid_search"
    assert provenance["conditions_split"] == "calm_nominal"
    assert provenance["seed_split"] == "validation"
    assert (provenance["seed_first"], provenance["seed_last"]) == (50000, 50001)
    assert provenance["n_episodes"] == 2
    assert provenance["n_grid_points"] == 4
    assert provenance["selection_rule"] == SELECTION_RULE
    assert provenance["date"] == "2026-12-02"
    assert provenance["grid"] == {name: list(values) for name, values in GRIDS["smoke"].items()}
    assert provenance["selected_score"]["success_rate"] == best.success_rate
    with open(summary, encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4


def test_run_tuning_defaults_to_todays_date(tmp_path: Path, repo_root: Path) -> None:
    output = tmp_path / "baseline.yaml"
    run_tuning(repo_root / "configs", 1, output, tmp_path / "grid.csv", grid="smoke")
    with open(output, encoding="utf-8") as handle:
        stamp = yaml.safe_load(handle)["baseline"]["provenance"]["date"]
    assert len(stamp) == 10
    assert stamp[4] == stamp[7] == "-"


@pytest.mark.parametrize("episodes", [0, 51])
def test_run_tuning_rejects_bad_episode_counts(
    tmp_path: Path, repo_root: Path, episodes: int
) -> None:
    with pytest.raises(ValueError, match="episodes"):
        run_tuning(repo_root / "configs", episodes, tmp_path / "b.yaml", tmp_path / "g.csv")


def test_run_tuning_rejects_unknown_grid(tmp_path: Path, repo_root: Path) -> None:
    with pytest.raises(ValueError, match="unknown grid"):
        run_tuning(repo_root / "configs", 1, tmp_path / "b.yaml", tmp_path / "g.csv", grid="huge")
    assert not (tmp_path / "b.yaml").exists()


def test_run_tuning_requires_the_validation_split(tmp_path: Path, repo_root: Path) -> None:
    configs = tmp_path / "configs"
    shutil.copytree(repo_root / "configs", configs)
    splits = configs / "env" / "splits.yaml"
    with open(splits, encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    del document["seed_splits"]["validation"]
    with open(splits, "w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle)
    with pytest.raises(ConfigError, match="validation"):
        run_tuning(configs, 1, tmp_path / "b.yaml", tmp_path / "g.csv", grid="smoke")


def test_script_main_smoke(
    script: ModuleType, tmp_path: Path, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output, summary = tmp_path / "baseline.yaml", tmp_path / "results" / "grid.csv"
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
            "--grid",
            "smoke",
        ]
    )
    assert code == 0
    assert isinstance(load_baseline_gains(output), BaselineGains)
    with open(summary, encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4
    printed = capsys.readouterr().out
    assert "evaluated 4 grid points" in printed
    assert str(output) in printed


def test_script_main_reports_errors_through_argparse(
    script: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        script.main(["--episodes", "0", "--output", str(tmp_path / "b.yaml"), "--grid", "smoke"])
    assert raised.value.code == 2
    assert "episodes" in capsys.readouterr().err


def test_script_defaults_point_at_the_repository(script: ModuleType, repo_root: Path) -> None:
    args = script.build_parser().parse_args([])
    assert args.config_dir == repo_root / "configs"
    assert args.episodes == 50
    assert args.output == repo_root / "configs" / "controllers" / "baseline.yaml"
    assert args.results == repo_root / "results" / "summaries" / "baseline_tuning.csv"
    assert args.grid == "coarse"


def test_script_rejects_unknown_grid_choice(script: ModuleType) -> None:
    with pytest.raises(SystemExit):
        script.build_parser().parse_args(["--grid", "huge"])
