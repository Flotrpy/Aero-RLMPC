from __future__ import annotations

import dataclasses
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from aero_rlmpc.controllers.residual import (
    ResidualConfig,
    residual_config_from_config,
    residual_config_to_mapping,
)
from aero_rlmpc.training.config import (
    PPOTrainingConfig,
    ppo_config_from_config,
    ppo_config_to_mapping,
)
from aero_rlmpc.utils._validation import as_mapping, as_number, check_keys, validated
from aero_rlmpc.utils.config import ConfigError, load_config


@dataclass(frozen=True)
class HybridTrainingConfig:
    ppo: PPOTrainingConfig
    residual: ResidualConfig

    def __post_init__(self) -> None:
        if not isinstance(self.ppo, PPOTrainingConfig):
            raise TypeError(f"ppo must be a PPOTrainingConfig, got {type(self.ppo).__name__}")
        if not isinstance(self.residual, ResidualConfig):
            raise TypeError(
                f"residual must be a ResidualConfig, got {type(self.residual).__name__}"
            )
        object.__setattr__(
            self, "ppo", dataclasses.replace(self.ppo, log_std_init=self.residual.log_sigma0)
        )


def _with_derived_log_std(ppo: Mapping[str, Any], residual: ResidualConfig) -> Mapping[str, Any]:
    policy = ppo.get("policy")
    if not isinstance(policy, Mapping):
        return ppo
    if "log_std_init" in policy:
        stated = as_number(policy["log_std_init"], "policy.log_std_init")
        if not math.isclose(stated, residual.log_sigma0, rel_tol=1e-9, abs_tol=1e-12):
            raise ConfigError(
                f"policy.log_std_init {stated} contradicts log(residual.sigma0) = "
                f"{residual.log_sigma0}; omit it to derive it from sigma0"
            )
    return {**ppo, "policy": {**policy, "log_std_init": residual.log_sigma0}}


def hybrid_config_from_config(
    mapping: Mapping[str, Any], name: str = "hybrid"
) -> HybridTrainingConfig:
    def build() -> HybridTrainingConfig:
        section = as_mapping(mapping, "hybrid")
        check_keys(section, "hybrid", ("ppo", "residual"))
        residual = residual_config_from_config(as_mapping(section["residual"], "residual"))
        ppo = _with_derived_log_std(as_mapping(section["ppo"], "ppo"), residual)
        return HybridTrainingConfig(ppo_config_from_config(ppo), residual)

    return validated(name, build)


def load_hybrid_config(
    path: str | os.PathLike[str], overrides: Iterable[str] = ()
) -> HybridTrainingConfig:
    return hybrid_config_from_config(load_config(path, overrides=overrides))


def hybrid_config_to_mapping(config: HybridTrainingConfig) -> dict[str, Any]:
    return {
        "ppo": ppo_config_to_mapping(config.ppo),
        "residual": residual_config_to_mapping(config.residual),
    }
