from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from aero_rlmpc.atmosphere import AtmosphereParams, AtmosphereSampling, sample_atmosphere
from aero_rlmpc.dynamics import VehicleParams, as_state
from aero_rlmpc.envs.config import EnvConfig, InitialStateBox
from aero_rlmpc.utils import episode_rngs, validate_seed

SPLIT_ATMOSPHERE_PRESET: Mapping[str, str] = MappingProxyType(
    {
        "train": "train",
        "validation": "train",
        "id_test": "train",
        "ood_wind": "train",
        "ood_atmos": "ood_atmos",
        "ood_combined": "ood_combined",
        "calm_nominal": "nominal",
    }
)

VehicleSampler = Callable[[np.random.Generator, VehicleParams], VehicleParams]


def sample_initial_state(rng: np.random.Generator, box: InitialStateBox) -> NDArray[np.float64]:
    return rng.uniform(box.low, box.high)


@dataclass(frozen=True)
class Scenario:
    episode_seed: int
    split: str | None
    initial_state: tuple[float, ...]
    atmosphere: AtmosphereParams
    vehicle: VehicleParams

    def __post_init__(self) -> None:
        object.__setattr__(self, "episode_seed", validate_seed(self.episode_seed))
        state = as_state(self.initial_state)
        object.__setattr__(self, "initial_state", tuple(float(value) for value in state))
        if not isinstance(self.atmosphere, AtmosphereParams):
            raise TypeError(
                f"atmosphere must be AtmosphereParams, got {type(self.atmosphere).__name__}"
            )
        if not isinstance(self.vehicle, VehicleParams):
            raise TypeError(f"vehicle must be VehicleParams, got {type(self.vehicle).__name__}")

    @property
    def initial_state_array(self) -> NDArray[np.float64]:
        return np.array(self.initial_state)


def resolve_atmosphere_preset(split: str, atmosphere_sampling: Mapping[str, object]) -> str:
    if split not in SPLIT_ATMOSPHERE_PRESET:
        raise ValueError(
            f"unknown split {split!r}; expected one of {sorted(SPLIT_ATMOSPHERE_PRESET)}"
        )
    preset = SPLIT_ATMOSPHERE_PRESET[split]
    if preset not in atmosphere_sampling:
        raise ValueError(
            f"split {split!r} needs atmosphere preset {preset!r}; available: "
            f"{sorted(atmosphere_sampling)}"
        )
    return preset


def build_scenario(
    episode_seed: int,
    split: str,
    atmosphere_sampling: Mapping[str, AtmosphereSampling],
    env_config: EnvConfig,
    vehicle: VehicleParams = VehicleParams(),  # noqa: B008
    vehicle_sampler: VehicleSampler | None = None,
) -> Scenario:
    preset = resolve_atmosphere_preset(split, atmosphere_sampling)
    rngs = episode_rngs(episode_seed, ("initial_state", "parameters"))
    initial_state = sample_initial_state(rngs["initial_state"], env_config.initial_state)
    atmosphere = sample_atmosphere(rngs["parameters"], atmosphere_sampling[preset])
    if vehicle_sampler is not None:
        vehicle = vehicle_sampler(rngs["parameters"], vehicle)
    return Scenario(
        episode_seed=episode_seed,
        split=split,
        initial_state=tuple(float(value) for value in initial_state),
        atmosphere=atmosphere,
        vehicle=vehicle,
    )


def split_episode_seeds(split: str, splits: Mapping[str, range]) -> range:
    if split not in splits:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(splits)}")
    return splits[split]
