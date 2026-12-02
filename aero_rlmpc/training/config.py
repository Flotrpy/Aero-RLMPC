from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from aero_rlmpc.atmosphere.density import require_finite
from aero_rlmpc.utils._validation import (
    as_bool,
    as_integer,
    as_mapping,
    as_number,
    as_string,
    check_keys,
    validated,
)
from aero_rlmpc.utils.config import ConfigError, load_config

ACTIVATIONS = ("tanh", "relu")
VEC_ENVS = ("dummy", "subproc")
DEVICES = ("cpu", "cuda", "auto")

_HYPERPARAMETER_KEYS = (
    "learning_rate",
    "n_steps",
    "batch_size",
    "n_epochs",
    "gamma",
    "gae_lambda",
    "clip_range",
    "ent_coef",
    "vf_coef",
    "max_grad_norm",
)
_POLICY_KEYS = ("net_arch", "activation", "log_std_init")
_NORMALIZATION_KEYS = ("norm_obs", "norm_reward", "clip_obs")
_TRAINING_KEYS = (
    "total_timesteps",
    "n_envs",
    "vec_env",
    "checkpoint_freq",
    "eval_freq",
    "eval_episodes",
    "device",
    "torch_threads",
)
_CONDITION_KEYS = ("train_split", "validation_split")


def _integer(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _flag(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _choice(name: str, value: object, options: Sequence[str]) -> str:
    if value not in options:
        raise ValueError(f"{name} must be one of {list(options)}, got {value!r}")
    return str(value)


def _name(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{name} must be non-empty")
    return value


def _layers(name: str, value: object) -> tuple[int, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of layer widths, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{name} must have at least one layer")
    return tuple(_integer(f"{name}[{index}]", item) for index, item in enumerate(value))


@dataclass(frozen=True)
class PPOTrainingConfig:
    learning_rate: float = 3.0e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch_pi: tuple[int, ...] = (64, 64)
    net_arch_vf: tuple[int, ...] = (64, 64)
    activation: str = "tanh"
    log_std_init: float = 0.0
    norm_obs: bool = True
    norm_reward: bool = False
    clip_obs: float = 10.0
    total_timesteps: int = 1_000_000
    n_envs: int = 1
    vec_env: str = "dummy"
    checkpoint_freq: int = 50_000
    eval_freq: int = 25_000
    eval_episodes: int = 50
    device: str = "cpu"
    torch_threads: int = 1
    train_split: str = "train"
    validation_split: str = "validation"

    def __post_init__(self) -> None:
        for name in ("n_steps", "batch_size", "n_epochs", "total_timesteps", "n_envs"):
            object.__setattr__(self, name, _integer(name, getattr(self, name)))
        for name in ("checkpoint_freq", "eval_freq", "eval_episodes", "torch_threads"):
            object.__setattr__(self, name, _integer(name, getattr(self, name)))
        rollout = self.n_steps * self.n_envs
        if rollout < 2:
            raise ValueError(f"n_steps * n_envs must be at least 2, got {rollout}")
        if rollout % self.batch_size:
            raise ValueError(
                f"batch_size {self.batch_size} must divide n_steps * n_envs = {rollout}"
            )
        for name in ("learning_rate", "clip_range", "max_grad_norm", "clip_obs"):
            value = require_finite(name, getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name} must be positive, got {value}")
            object.__setattr__(self, name, value)
        for name in ("ent_coef", "vf_coef"):
            value = require_finite(name, getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
            object.__setattr__(self, name, value)
        gamma = require_finite("gamma", self.gamma)
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma must lie in (0, 1], got {gamma}")
        lam = require_finite("gae_lambda", self.gae_lambda)
        if not 0.0 <= lam <= 1.0:
            raise ValueError(f"gae_lambda must lie in [0, 1], got {lam}")
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "gae_lambda", lam)
        object.__setattr__(self, "log_std_init", require_finite("log_std_init", self.log_std_init))
        object.__setattr__(self, "net_arch_pi", _layers("net_arch_pi", self.net_arch_pi))
        object.__setattr__(self, "net_arch_vf", _layers("net_arch_vf", self.net_arch_vf))
        object.__setattr__(self, "activation", _choice("activation", self.activation, ACTIVATIONS))
        object.__setattr__(self, "vec_env", _choice("vec_env", self.vec_env, VEC_ENVS))
        object.__setattr__(self, "device", _choice("device", self.device, DEVICES))
        object.__setattr__(self, "norm_obs", _flag("norm_obs", self.norm_obs))
        object.__setattr__(self, "norm_reward", _flag("norm_reward", self.norm_reward))
        object.__setattr__(self, "train_split", _name("train_split", self.train_split))
        object.__setattr__(
            self, "validation_split", _name("validation_split", self.validation_split)
        )


def ppo_config_from_config(mapping: Mapping[str, Any], name: str = "ppo") -> PPOTrainingConfig:
    def build() -> PPOTrainingConfig:
        section = as_mapping(mapping, "ppo")
        check_keys(
            section, "ppo", ("hyperparameters", "policy", "normalization", "training", "conditions")
        )
        hyper = as_mapping(section["hyperparameters"], "hyperparameters")
        check_keys(hyper, "hyperparameters", _HYPERPARAMETER_KEYS)
        policy = as_mapping(section["policy"], "policy")
        check_keys(policy, "policy", _POLICY_KEYS)
        arch = as_mapping(policy["net_arch"], "policy.net_arch")
        check_keys(arch, "policy.net_arch", ("pi", "vf"))
        normalization = as_mapping(section["normalization"], "normalization")
        check_keys(normalization, "normalization", _NORMALIZATION_KEYS)
        training = as_mapping(section["training"], "training")
        check_keys(training, "training", _TRAINING_KEYS)
        conditions = as_mapping(section["conditions"], "conditions")
        check_keys(conditions, "conditions", _CONDITION_KEYS)
        return PPOTrainingConfig(
            learning_rate=as_number(hyper["learning_rate"], "hyperparameters.learning_rate"),
            n_steps=as_integer(hyper["n_steps"], "hyperparameters.n_steps"),
            batch_size=as_integer(hyper["batch_size"], "hyperparameters.batch_size"),
            n_epochs=as_integer(hyper["n_epochs"], "hyperparameters.n_epochs"),
            gamma=as_number(hyper["gamma"], "hyperparameters.gamma"),
            gae_lambda=as_number(hyper["gae_lambda"], "hyperparameters.gae_lambda"),
            clip_range=as_number(hyper["clip_range"], "hyperparameters.clip_range"),
            ent_coef=as_number(hyper["ent_coef"], "hyperparameters.ent_coef"),
            vf_coef=as_number(hyper["vf_coef"], "hyperparameters.vf_coef"),
            max_grad_norm=as_number(hyper["max_grad_norm"], "hyperparameters.max_grad_norm"),
            net_arch_pi=_layer_list(arch["pi"], "policy.net_arch.pi"),
            net_arch_vf=_layer_list(arch["vf"], "policy.net_arch.vf"),
            activation=as_string(policy["activation"], "policy.activation"),
            log_std_init=as_number(policy["log_std_init"], "policy.log_std_init"),
            norm_obs=as_bool(normalization["norm_obs"], "normalization.norm_obs"),
            norm_reward=as_bool(normalization["norm_reward"], "normalization.norm_reward"),
            clip_obs=as_number(normalization["clip_obs"], "normalization.clip_obs"),
            total_timesteps=as_integer(training["total_timesteps"], "training.total_timesteps"),
            n_envs=as_integer(training["n_envs"], "training.n_envs"),
            vec_env=as_string(training["vec_env"], "training.vec_env"),
            checkpoint_freq=as_integer(training["checkpoint_freq"], "training.checkpoint_freq"),
            eval_freq=as_integer(training["eval_freq"], "training.eval_freq"),
            eval_episodes=as_integer(training["eval_episodes"], "training.eval_episodes"),
            device=as_string(training["device"], "training.device"),
            torch_threads=as_integer(training["torch_threads"], "training.torch_threads"),
            train_split=as_string(conditions["train_split"], "conditions.train_split"),
            validation_split=as_string(
                conditions["validation_split"], "conditions.validation_split"
            ),
        )

    return validated(name, build)


def _layer_list(value: object, where: str) -> tuple[int, ...]:
    if not isinstance(value, list | tuple):
        raise ConfigError(f"{where} must be a list, got {value!r}")
    return tuple(as_integer(item, f"{where}[{index}]") for index, item in enumerate(value))


def load_ppo_config(
    path: str | os.PathLike[str], overrides: Iterable[str] = ()
) -> PPOTrainingConfig:
    section = as_mapping(load_config(path, overrides=overrides).get("ppo"), "'ppo'")
    return ppo_config_from_config(section)


def ppo_config_to_mapping(config: PPOTrainingConfig) -> dict[str, Any]:
    return {
        "hyperparameters": {
            "learning_rate": config.learning_rate,
            "n_steps": config.n_steps,
            "batch_size": config.batch_size,
            "n_epochs": config.n_epochs,
            "gamma": config.gamma,
            "gae_lambda": config.gae_lambda,
            "clip_range": config.clip_range,
            "ent_coef": config.ent_coef,
            "vf_coef": config.vf_coef,
            "max_grad_norm": config.max_grad_norm,
        },
        "policy": {
            "net_arch": {"pi": list(config.net_arch_pi), "vf": list(config.net_arch_vf)},
            "activation": config.activation,
            "log_std_init": config.log_std_init,
        },
        "normalization": {
            "norm_obs": config.norm_obs,
            "norm_reward": config.norm_reward,
            "clip_obs": config.clip_obs,
        },
        "training": {
            "total_timesteps": config.total_timesteps,
            "n_envs": config.n_envs,
            "vec_env": config.vec_env,
            "checkpoint_freq": config.checkpoint_freq,
            "eval_freq": config.eval_freq,
            "eval_episodes": config.eval_episodes,
            "device": config.device,
            "torch_threads": config.torch_threads,
        },
        "conditions": {
            "train_split": config.train_split,
            "validation_split": config.validation_split,
        },
    }
