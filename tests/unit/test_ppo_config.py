from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from aero_rlmpc.training import (
    PPOTrainingConfig,
    load_ppo_config,
    ppo_config_from_config,
    ppo_config_to_mapping,
)
from aero_rlmpc.utils import ConfigError

CONFIG: dict[str, Any] = {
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
    "policy": {"net_arch": {"pi": [8, 8], "vf": [16]}, "activation": "relu", "log_std_init": -1.0},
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


def test_defaults_match_the_spec_and_are_frozen() -> None:
    config = PPOTrainingConfig()
    assert (config.learning_rate, config.n_steps, config.batch_size) == (3.0e-4, 2048, 64)
    assert (config.n_epochs, config.gamma, config.gae_lambda) == (10, 0.99, 0.95)
    assert (config.clip_range, config.ent_coef, config.vf_coef) == (0.2, 0.0, 0.5)
    assert config.max_grad_norm == 0.5
    assert config.net_arch_pi == config.net_arch_vf == (64, 64)
    assert config.activation == "tanh"
    assert config.norm_obs is True
    assert config.norm_reward is False
    assert config.total_timesteps == 1_000_000
    assert (config.checkpoint_freq, config.eval_freq, config.eval_episodes) == (50_000, 25_000, 50)
    assert (config.device, config.torch_threads, config.n_envs) == ("cpu", 1, 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.n_steps = 1  # type: ignore[misc]


def test_loader_builds_config_from_mapping() -> None:
    config = ppo_config_from_config(CONFIG)
    assert config == PPOTrainingConfig(
        learning_rate=1.0e-3,
        n_steps=32,
        batch_size=16,
        n_epochs=3,
        gamma=0.9,
        gae_lambda=0.8,
        clip_range=0.1,
        ent_coef=0.01,
        vf_coef=0.25,
        max_grad_norm=1.0,
        net_arch_pi=(8, 8),
        net_arch_vf=(16,),
        activation="relu",
        log_std_init=-1.0,
        norm_obs=False,
        norm_reward=True,
        clip_obs=5.0,
        total_timesteps=64,
        n_envs=2,
        vec_env="subproc",
        checkpoint_freq=32,
        eval_freq=16,
        eval_episodes=2,
        device="auto",
        torch_threads=2,
        train_split="calm_nominal",
        validation_split="calm_nominal",
    )


def test_config_round_trips_through_its_mapping() -> None:
    config = ppo_config_from_config(CONFIG)
    assert ppo_config_to_mapping(config) == CONFIG
    assert ppo_config_from_config(ppo_config_to_mapping(PPOTrainingConfig())) == PPOTrainingConfig()


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("n_steps", 0, ValueError),
        ("n_steps", 2.0, TypeError),
        ("n_steps", True, TypeError),
        ("batch_size", 0, ValueError),
        ("batch_size", 48, ValueError),
        ("n_epochs", 0, ValueError),
        ("total_timesteps", 0, ValueError),
        ("n_envs", 0, ValueError),
        ("checkpoint_freq", 0, ValueError),
        ("eval_freq", -1, ValueError),
        ("eval_episodes", 0, ValueError),
        ("torch_threads", 0, ValueError),
        ("learning_rate", 0.0, ValueError),
        ("learning_rate", float("nan"), ValueError),
        ("learning_rate", "fast", TypeError),
        ("clip_range", -0.1, ValueError),
        ("max_grad_norm", 0.0, ValueError),
        ("clip_obs", 0.0, ValueError),
        ("ent_coef", -0.1, ValueError),
        ("vf_coef", -1.0, ValueError),
        ("gamma", 0.0, ValueError),
        ("gamma", 1.1, ValueError),
        ("gae_lambda", -0.1, ValueError),
        ("gae_lambda", 1.1, ValueError),
        ("log_std_init", float("inf"), ValueError),
        ("net_arch_pi", (), ValueError),
        ("net_arch_pi", (64, 0), ValueError),
        ("net_arch_vf", "64", TypeError),
        ("net_arch_vf", (64.0,), TypeError),
        ("activation", "swish", ValueError),
        ("vec_env", "thread", ValueError),
        ("device", "tpu", ValueError),
        ("norm_obs", 1, TypeError),
        ("norm_reward", "no", TypeError),
        ("train_split", "", ValueError),
        ("train_split", 3, TypeError),
        ("validation_split", "", ValueError),
    ],
)
def test_config_validation(name: str, value: object, error: type[Exception]) -> None:
    with pytest.raises(error, match=name):
        PPOTrainingConfig(**{name: value})  # type: ignore[arg-type]


def test_rollout_must_hold_at_least_two_transitions() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        PPOTrainingConfig(n_steps=1, batch_size=1)
    assert PPOTrainingConfig(n_steps=1, n_envs=2, batch_size=2).n_envs == 2


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (mutate(("extra",), 1), "unknown keys"),
        (mutate(("hyperparameters",), KeyError), "missing keys"),
        (mutate(("hyperparameters", "extra"), 1), "unknown keys"),
        (mutate(("hyperparameters", "n_steps"), KeyError), "missing keys"),
        (mutate(("hyperparameters",), [1]), "hyperparameters"),
        (mutate(("policy",), 3), "policy"),
        (mutate(("policy", "net_arch"), [64]), "policy.net_arch"),
        (mutate(("policy", "net_arch", "extra"), [1]), "unknown keys"),
        (mutate(("policy", "net_arch", "pi"), "64"), "policy.net_arch.pi"),
        (mutate(("policy", "net_arch", "vf"), [64, "x"]), "policy.net_arch.vf"),
        (mutate(("policy", "net_arch", "vf"), []), "net_arch_vf"),
        (mutate(("policy", "activation"), 5), "policy.activation"),
        (mutate(("policy", "activation"), "swish"), "activation"),
        (mutate(("normalization",), "yes"), "normalization"),
        (mutate(("normalization", "norm_obs"), "yes"), "normalization.norm_obs"),
        (mutate(("training",), 1), "training"),
        (mutate(("training", "extra"), 1), "unknown keys"),
        (mutate(("conditions",), None), "conditions"),
        (mutate(("conditions", "train_split"), 3), "conditions.train_split"),
        (mutate(("conditions", "validation_split"), ""), "validation_split"),
        (mutate(("hyperparameters", "n_steps"), 32.0), "hyperparameters.n_steps"),
        (mutate(("hyperparameters", "learning_rate"), "x"), "hyperparameters.learning_rate"),
        (mutate(("hyperparameters", "learning_rate"), -1.0), "learning_rate"),
        (mutate(("hyperparameters", "batch_size"), 5), "batch_size"),
        (mutate(("training", "vec_env"), "thread"), "vec_env"),
        (mutate(("training", "device"), 0), "training.device"),
        (mutate(("training", "n_envs"), True), "training.n_envs"),
    ],
)
def test_loader_rejects_malformed_config(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        ppo_config_from_config(config)


def test_loader_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError, match="ppo"):
        ppo_config_from_config([1, 2])  # type: ignore[arg-type]


def test_load_ppo_config_reads_the_shipped_yaml(repo_root: Path) -> None:
    config = load_ppo_config(repo_root / "configs" / "controllers" / "ppo.yaml")
    assert config == PPOTrainingConfig()
    header = (repo_root / "configs" / "controllers" / "ppo.yaml").read_text(encoding="utf-8")
    assert header.startswith("# Provisional PPO settings")


def test_load_ppo_config_applies_overrides(repo_root: Path) -> None:
    path = repo_root / "configs" / "controllers" / "ppo.yaml"
    config = load_ppo_config(
        path, ["ppo.training.total_timesteps=128", "ppo.conditions.train_split=calm_nominal"]
    )
    assert config.total_timesteps == 128
    assert config.train_split == "calm_nominal"


def test_load_ppo_config_requires_a_ppo_section(tmp_yaml: Callable[..., Path]) -> None:
    with pytest.raises(ConfigError, match="'ppo'"):
        load_ppo_config(tmp_yaml("other: 1\n"))
    with pytest.raises(ConfigError, match="not found"):
        load_ppo_config(tmp_yaml("a: 1\n").with_name("missing.yaml"))
