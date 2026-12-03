from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from aero_rlmpc.controllers import ResidualConfig
from aero_rlmpc.controllers.residual import (
    residual_config_from_config,
    residual_config_to_mapping,
)
from aero_rlmpc.training import (
    HybridTrainingConfig,
    PPOTrainingConfig,
    hybrid_config_from_config,
    hybrid_config_to_mapping,
    load_hybrid_config,
    load_ppo_config,
    ppo_config_to_mapping,
)
from aero_rlmpc.utils import ConfigError

CONFIG: dict[str, Any] = {
    "ppo": {
        "hyperparameters": {
            "learning_rate": 1.0e-3,
            "n_steps": 32,
            "batch_size": 16,
            "n_epochs": 3,
            "gamma": 0.9,
            "gae_lambda": 0.8,
            "clip_range": 0.1,
            "ent_coef": 0.01,
            "vf_coef": 0.25,
            "max_grad_norm": 1.0,
        },
        "policy": {"net_arch": {"pi": [8, 8], "vf": [16]}, "activation": "relu"},
        "normalization": {"norm_obs": False, "norm_reward": True, "clip_obs": 5.0},
        "training": {
            "total_timesteps": 64,
            "n_envs": 2,
            "vec_env": "subproc",
            "checkpoint_freq": 32,
            "eval_freq": 16,
            "eval_episodes": 2,
            "device": "auto",
            "torch_threads": 2,
        },
        "conditions": {"train_split": "calm_nominal", "validation_split": "calm_nominal"},
    },
    "residual": {"rho_beta": 0.5, "sigma0": 0.05},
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


def test_residual_section_round_trips() -> None:
    config = residual_config_from_config({"rho_beta": 0.5, "sigma0": 0.05})
    assert config == ResidualConfig(rho_beta=0.5, sigma0=0.05)
    assert residual_config_to_mapping(config) == {"rho_beta": 0.5, "sigma0": 0.05}
    assert residual_config_from_config(residual_config_to_mapping(config)) == config


@pytest.mark.parametrize(
    "section",
    [
        [0.2],
        {"rho_beta": 0.2},
        {"rho_beta": 0.2, "sigma0": 0.1, "extra": 1},
        {"rho_beta": "0.2", "sigma0": 0.1},
        {"rho_beta": 0.2, "sigma0": True},
        {"rho_beta": 0.0, "sigma0": 0.1},
        {"rho_beta": 1.5, "sigma0": 0.1},
        {"rho_beta": 0.2, "sigma0": -0.1},
    ],
)
def test_residual_section_is_strict(section: Any) -> None:
    with pytest.raises(ConfigError, match="residual"):
        residual_config_from_config(section)


def test_hybrid_config_derives_the_initial_log_std(tiny_config: PPOTrainingConfig) -> None:
    config = HybridTrainingConfig(tiny_config, ResidualConfig(sigma0=0.1))
    assert config.ppo.log_std_init == pytest.approx(math.log(0.1))
    assert config.ppo.log_std_init == config.residual.log_sigma0
    assert config.ppo == dataclasses.replace(tiny_config, log_std_init=math.log(0.1))
    assert tiny_config.log_std_init == 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.residual = ResidualConfig()  # type: ignore[misc]


def test_hybrid_config_checks_its_parts(tiny_config: PPOTrainingConfig) -> None:
    with pytest.raises(TypeError, match="ppo"):
        HybridTrainingConfig({"n_steps": 1}, ResidualConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="residual"):
        HybridTrainingConfig(tiny_config, 0.2)  # type: ignore[arg-type]


def test_loader_builds_the_config_from_a_mapping() -> None:
    config = hybrid_config_from_config(CONFIG)
    assert config.residual == ResidualConfig(rho_beta=0.5, sigma0=0.05)
    assert config.ppo.log_std_init == pytest.approx(math.log(0.05))
    assert config.ppo.activation == "relu"
    assert (config.ppo.n_steps, config.ppo.n_envs, config.ppo.vec_env) == (32, 2, "subproc")


def test_config_round_trips_through_its_mapping() -> None:
    config = hybrid_config_from_config(CONFIG)
    mapping = hybrid_config_to_mapping(config)
    assert mapping["residual"] == {"rho_beta": 0.5, "sigma0": 0.05}
    assert mapping["ppo"] == ppo_config_to_mapping(config.ppo)
    assert hybrid_config_from_config(mapping) == config


def test_a_stated_log_std_must_agree_with_sigma0() -> None:
    agreeing = mutate(("ppo", "policy", "log_std_init"), math.log(0.05))
    assert hybrid_config_from_config(agreeing) == hybrid_config_from_config(CONFIG)
    with pytest.raises(ConfigError, match="contradicts"):
        hybrid_config_from_config(mutate(("ppo", "policy", "log_std_init"), 0.0))
    with pytest.raises(ConfigError, match=r"policy\.log_std_init"):
        hybrid_config_from_config(mutate(("ppo", "policy", "log_std_init"), "x"))


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (mutate(("extra",), 1), "unknown keys"),
        (mutate(("ppo",), KeyError), "missing keys"),
        (mutate(("residual",), KeyError), "missing keys"),
        (mutate(("ppo",), [1]), "ppo"),
        (mutate(("residual",), 3), "residual"),
        (mutate(("residual", "rho_beta"), 2.0), "rho_beta"),
        (mutate(("residual", "extra"), 1), "unknown keys"),
        (mutate(("ppo", "policy"), 3), "policy"),
        (mutate(("ppo", "policy"), KeyError), "missing keys"),
        (mutate(("ppo", "hyperparameters", "n_steps"), KeyError), "missing keys"),
        (mutate(("ppo", "training", "extra"), 1), "unknown keys"),
        (mutate(("ppo", "hyperparameters", "batch_size"), 5), "batch_size"),
    ],
)
def test_loader_rejects_malformed_config(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        hybrid_config_from_config(config)


def test_loader_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError, match="hybrid"):
        hybrid_config_from_config([1, 2])  # type: ignore[arg-type]


def test_shipped_hybrid_yaml_matches_the_ppo_yaml_except_the_residual(repo_root: Path) -> None:
    directory = repo_root / "configs" / "controllers"
    hybrid = load_hybrid_config(directory / "hybrid.yaml")
    standalone = load_ppo_config(directory / "ppo.yaml")
    assert hybrid.residual == ResidualConfig(rho_beta=0.2, sigma0=0.1)
    assert hybrid.ppo.log_std_init == pytest.approx(math.log(0.1))
    assert hybrid.ppo == dataclasses.replace(standalone, log_std_init=hybrid.ppo.log_std_init)
    assert hybrid.ppo.total_timesteps == 1_000_000
    assert hybrid.ppo.net_arch_pi == (64, 64)
    text = (directory / "hybrid.yaml").read_text(encoding="utf-8")
    assert text.startswith("# Provisional hybrid MPC + residual PPO settings")


def test_load_hybrid_config_applies_overrides(repo_root: Path) -> None:
    config = load_hybrid_config(
        repo_root / "configs" / "controllers" / "hybrid.yaml",
        ["ppo.training.total_timesteps=128", "residual.rho_beta=0.05", "residual.sigma0=0.2"],
    )
    assert config.ppo.total_timesteps == 128
    assert config.residual == ResidualConfig(rho_beta=0.05, sigma0=0.2)
    assert config.ppo.log_std_init == pytest.approx(math.log(0.2))


def test_load_hybrid_config_reports_missing_files_and_sections(
    tmp_yaml: Callable[..., Path],
) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_hybrid_config(tmp_yaml("a: 1\n").with_name("missing.yaml"))
    with pytest.raises(ConfigError, match="missing keys"):
        load_hybrid_config(tmp_yaml("ppo: {}\n"))
