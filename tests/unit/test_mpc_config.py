from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from aero_rlmpc.controllers import BaselineGains, MPCController
from aero_rlmpc.controllers.mpc_config import (
    MPCConfig,
    load_mpc_config,
    mpc_config_from_config,
    mpc_config_to_mapping,
)
from aero_rlmpc.envs import EnvConfig
from aero_rlmpc.utils import ConfigError

CONFIG: dict[str, Any] = {
    "horizon": 12,
    "warm_start": False,
    "weights": {
        "q": [1.0, 2.0, 3.0, 4.0, 5.0, 0.0],
        "r": [0.1, 0.2],
        "r_delta": [0.0, 0.3],
        "slack": 500.0,
    },
    "constraints": {"altitude_floor": -0.1},
    "solver": {"max_iter": 50, "tol_gap_abs": 1e-7, "tol_gap_rel": 1e-6, "tol_feas": 1e-5},
    "provenance": {"method": "manual", "n_episodes": 3},
}


def mutate(path: tuple[str, ...], value: object) -> dict[str, Any]:
    config = copy.deepcopy(CONFIG)
    node = config
    for key in path[:-1]:
        node = node[key]
    if value is KeyError:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return config


def test_defaults_are_valid_and_frozen() -> None:
    config = MPCConfig()
    assert config.horizon == 20
    assert len(config.q) == 6
    assert config.altitude_floor == -0.05
    assert len(config.r) == len(config.r_delta) == 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.horizon = 3  # type: ignore[misc]


def test_loader_builds_config_from_mapping() -> None:
    config = mpc_config_from_config(CONFIG)
    assert config == MPCConfig(
        horizon=12,
        q=(1.0, 2.0, 3.0, 4.0, 5.0, 0.0),
        r=(0.1, 0.2),
        r_delta=(0.0, 0.3),
        slack_weight=500.0,
        altitude_floor=-0.1,
        max_iter=50,
        tol_gap_abs=1e-7,
        tol_gap_rel=1e-6,
        tol_feas=1e-5,
        warm_start=False,
    )
    assert config.provenance == CONFIG["provenance"]


def test_config_round_trips_through_its_mapping() -> None:
    config = mpc_config_from_config(CONFIG)
    mapping = mpc_config_to_mapping(config)
    assert mapping == CONFIG
    assert mpc_config_from_config(mapping) == config
    assert mpc_config_from_config(mpc_config_to_mapping(MPCConfig())) == MPCConfig()


def test_provenance_is_optional_and_read_only() -> None:
    config = copy.deepcopy(CONFIG)
    del config["provenance"]
    loaded = mpc_config_from_config(config)
    assert loaded.provenance == {}
    with pytest.raises(TypeError):
        loaded.provenance["method"] = "x"  # type: ignore[index]


def test_provenance_does_not_affect_equality() -> None:
    assert MPCConfig(provenance={"a": 1}) == MPCConfig()
    assert hash(MPCConfig(provenance={"a": 1})) == hash(MPCConfig())


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("horizon", 0, ValueError),
        ("horizon", 2.0, TypeError),
        ("horizon", True, TypeError),
        ("max_iter", 0, ValueError),
        ("warm_start", 1, TypeError),
        ("q", (1.0,) * 5, ValueError),
        ("q", "abcdef", TypeError),
        ("q", (1.0, 1.0, 1.0, 1.0, 1.0, -1e-9), ValueError),
        ("q", (1.0, 1.0, 1.0, 1.0, 1.0, float("nan")), ValueError),
        ("r", (0.1, 0.0), ValueError),
        ("r", (0.1,), ValueError),
        ("r_delta", (0.1, -0.1), ValueError),
        ("slack_weight", 0.0, ValueError),
        ("altitude_floor", 0.01, ValueError),
        ("altitude_floor", float("nan"), ValueError),
        ("slack_weight", float("inf"), ValueError),
        ("tol_gap_abs", 0.0, ValueError),
        ("tol_gap_rel", -1.0, ValueError),
        ("tol_feas", 0.0, ValueError),
        ("provenance", [1], ConfigError),
    ],
)
def test_config_validation(name: str, value: object, error: type[Exception]) -> None:
    with pytest.raises(error, match=name):
        MPCConfig(**{name: value})  # type: ignore[arg-type]


def test_zero_state_and_rate_weights_are_allowed() -> None:
    config = MPCConfig(q=(0.0,) * 6, r_delta=(0.0, 0.0))
    assert config.q == (0.0,) * 6


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (mutate(("horizon",), KeyError), "missing keys"),
        (mutate(("extra",), 1), "unknown keys"),
        (mutate(("weights",), [1.0]), "weights"),
        (mutate(("solver",), 3), "solver"),
        (mutate(("constraints",), 3), "constraints"),
        (mutate(("constraints", "altitude_floor"), KeyError), "missing keys"),
        (mutate(("constraints", "extra"), 1.0), "unknown keys"),
        (mutate(("constraints", "altitude_floor"), "low"), "constraints.altitude_floor"),
        (mutate(("constraints", "altitude_floor"), 0.5), "altitude_floor"),
        (mutate(("provenance",), "text"), "provenance"),
        (mutate(("weights", "q"), KeyError), "missing keys"),
        (mutate(("weights", "extra"), 1.0), "unknown keys"),
        (mutate(("solver", "extra"), 1.0), "unknown keys"),
        (mutate(("horizon",), 12.0), "mpc.horizon"),
        (mutate(("horizon",), True), "mpc.horizon"),
        (mutate(("horizon",), 0), "horizon"),
        (mutate(("warm_start",), "yes"), "warm_start"),
        (mutate(("weights", "q"), "abcdef"), "weights.q"),
        (mutate(("weights", "q"), [1.0, 1.0]), "q"),
        (mutate(("weights", "q"), [1.0, 1.0, 1.0, 1.0, 1.0, "x"]), "weights.q"),
        (mutate(("weights", "r"), [0.1, -0.1]), "r"),
        (mutate(("weights", "slack"), "big"), "weights.slack"),
        (mutate(("weights", "slack"), 0.0), "slack_weight"),
        (mutate(("solver", "max_iter"), 1.5), "solver.max_iter"),
        (mutate(("solver", "tol_feas"), False), "solver.tol_feas"),
        (mutate(("solver", "tol_gap_abs"), -1.0), "tol_gap_abs"),
    ],
)
def test_loader_rejects_malformed_config(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        mpc_config_from_config(config)


def test_loader_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError, match="mpc"):
        mpc_config_from_config([1, 2])  # type: ignore[arg-type]


def test_load_mpc_config_reads_yaml(tmp_yaml: Callable[..., Path]) -> None:
    path = tmp_yaml(
        """
        mpc:
          horizon: 5
          warm_start: true
          weights:
            q: [1, 1, 1, 1, 1, 1]
            r: [1, 1]
            r_delta: [0, 0]
            slack: 10
          constraints:
            altitude_floor: 0.0
          solver:
            max_iter: 20
            tol_gap_abs: 1.0e-8
            tol_gap_rel: 1.0e-8
            tol_feas: 1.0e-8
        """
    )
    config = load_mpc_config(path)
    assert config.horizon == 5
    assert config.q == (1.0,) * 6
    assert config.altitude_floor == 0.0
    assert config.provenance == {}


def test_load_mpc_config_requires_the_mpc_section(tmp_yaml: Callable[..., Path]) -> None:
    with pytest.raises(ConfigError, match="'mpc'"):
        load_mpc_config(tmp_yaml("other: 1\n"))


def test_shipped_config_loads_and_fits_the_default_environment(repo_root: Path) -> None:
    path = repo_root / "configs" / "controllers" / "mpc.yaml"
    with open(path, encoding="utf-8") as handle:
        first_line = handle.readline().rstrip("\n")
    assert first_line == (
        "# Provisional normalized toy weights; tuned in simulation only. "
        "See docs/SPECIFICATION.md §5.5."
    )
    config = load_mpc_config(path)
    assert config.horizon == 20
    assert config.altitude_floor == -0.05
    MPCController.from_config(config, EnvConfig(), BaselineGains())


def test_shipped_provenance_uses_validation_seeds_only(repo_root: Path) -> None:
    provenance = load_mpc_config(repo_root / "configs" / "controllers" / "mpc.yaml").provenance
    assert provenance["conditions_split"] == "calm_nominal"
    assert provenance["seed_split"] == "validation"
    assert 50000 <= provenance["seed_first"] <= provenance["seed_last"] < 50050
    assert provenance["n_episodes"] == provenance["seed_last"] - provenance["seed_first"] + 1
    assert provenance["selected"] in provenance["candidates"]
    assert provenance["n_candidates"] == len(provenance["candidates"])
    assert provenance["selected_score"]["success_rate"] > 0.0
