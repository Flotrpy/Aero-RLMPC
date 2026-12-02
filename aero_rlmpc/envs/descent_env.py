from __future__ import annotations

import dataclasses
import math
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.atmosphere import (
    AtmosphereSampling,
    WindConfig,
    load_atmosphere_presets,
    load_wind_config,
    sample_wind_model,
)
from aero_rlmpc.dynamics import (
    OMEGA,
    THETA,
    VX,
    VZ,
    VehicleParams,
    VehicleRandomizationConfig,
    WindFn,
    X,
    Z,
    as_state,
    clip_action,
    load_vehicle_params,
    load_vehicle_randomization,
    simulate_step,
)
from aero_rlmpc.envs.config import EnvConfig, load_env_config
from aero_rlmpc.envs.scenarios import (
    Scenario,
    VehicleSampler,
    build_scenario,
    check_split_coverage,
    resolve_atmosphere_preset,
)
from aero_rlmpc.envs.sensors import SensorModel
from aero_rlmpc.utils import episode_rngs, validate_seed

WindFactory = Callable[[Scenario, Mapping[str, np.random.Generator]], WindFn | None]

_OPTION_KEYS = ("episode_seed", "split", "initial_state")
_TERMINAL_OUTCOMES = frozenset({"success", "hard_touchdown", "tilt_limit", "out_of_bounds"})
_TIME_TOLERANCE = 1e-9
_TOUCHDOWN_CAP = 10.0


def default_config_dir() -> Path:
    path = Path(__file__).resolve().parents[2] / "configs"
    if not path.is_dir():
        raise FileNotFoundError(
            f"default config directory {path} does not exist; pass explicit config objects "
            "or a config directory"
        )
    return path


class DescentEnv(gym.Env[NDArray[np.float64], NDArray[np.float64]]):
    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        config: EnvConfig | None = None,
        split: str = "train",
        *,
        atmosphere_sampling: Mapping[str, AtmosphereSampling],
        vehicle: VehicleParams | None = None,
        vehicle_sampler: VehicleSampler | None = None,
        wind_factory: WindFactory | None = None,
        wind_config: WindConfig | None = None,
        vehicle_randomization: VehicleRandomizationConfig | None = None,
    ) -> None:
        super().__init__()
        self._config = EnvConfig() if config is None else config
        if not isinstance(self._config, EnvConfig):
            raise TypeError(f"config must be EnvConfig, got {type(self._config).__name__}")
        self._atmosphere_sampling = dict(atmosphere_sampling)
        resolve_atmosphere_preset(split, self._atmosphere_sampling)
        self._split = split
        self._vehicle = VehicleParams() if vehicle is None else vehicle
        for name, value, expected in (
            ("wind_config", wind_config, WindConfig),
            ("vehicle_randomization", vehicle_randomization, VehicleRandomizationConfig),
        ):
            if value is not None and not isinstance(value, expected):
                raise TypeError(f"{name} must be {expected.__name__}, got {type(value).__name__}")
        if wind_config is not None and wind_factory is not None:
            raise ValueError("wind_config and wind_factory are mutually exclusive")
        if vehicle_randomization is not None and vehicle_sampler is not None:
            raise ValueError("vehicle_randomization and vehicle_sampler are mutually exclusive")
        check_split_coverage(wind_config, vehicle_randomization)
        if vehicle_randomization is not None:
            vehicle_randomization.check_nominal(self._vehicle)
        self._vehicle_sampler = vehicle_sampler
        self._wind_factory = wind_factory
        self._wind_config = wind_config
        self._vehicle_randomization = vehicle_randomization
        self._sensors = SensorModel(tuple(self._config.sensors.noise_std))
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0]), high=np.array([1.0, 1.0]), dtype=np.float64
        )
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float64)
        self._scenario: Scenario | None = None
        self._state: NDArray[np.float64] | None = None
        self._wind_fn: WindFn | None = None
        self._noise_rng = np.random.default_rng()
        self._applied = np.zeros(2)
        self._steps = 0
        self._done = False
        self._outcome: str | None = None

    @classmethod
    def from_files(
        cls,
        env_config_path: str | os.PathLike[str],
        atmosphere_path: str | os.PathLike[str],
        split: str = "train",
        vehicle_path: str | os.PathLike[str] | None = None,
        wind_path: str | os.PathLike[str] | None = None,
        vehicle_randomization_path: str | os.PathLike[str] | None = None,
        **kwargs: Any,
    ) -> DescentEnv:
        vehicle = None if vehicle_path is None else load_vehicle_params(vehicle_path)
        _load_into(kwargs, "wind_config", wind_path, load_wind_config)
        _load_into(
            kwargs, "vehicle_randomization", vehicle_randomization_path, load_vehicle_randomization
        )
        return cls(
            load_env_config(env_config_path),
            split,
            atmosphere_sampling=load_atmosphere_presets(atmosphere_path)[1],
            vehicle=vehicle,
            **kwargs,
        )

    @property
    def config(self) -> EnvConfig:
        return self._config

    @property
    def scenario(self) -> Scenario:
        if self._scenario is None:
            raise RuntimeError("scenario is unavailable before reset()")
        return self._scenario

    @property
    def wind_model(self) -> WindFn | None:
        return self._wind_fn

    @property
    def state(self) -> NDArray[np.float64]:
        if self._state is None:
            raise RuntimeError("state is unavailable before reset()")
        return self._state.copy()

    @property
    def time(self) -> float:
        return self._steps * self._config.timing.dt

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        super().reset(seed=seed)
        opts = {} if options is None else dict(options)
        unknown = sorted(set(opts) - set(_OPTION_KEYS))
        if unknown:
            raise ValueError(
                f"unknown reset options {unknown}; expected a subset of {_OPTION_KEYS}"
            )
        if "episode_seed" in opts:
            episode_seed = validate_seed(opts["episode_seed"])
        else:
            episode_seed = int(self.np_random.integers(0, 2**63))
        split = opts.get("split", self._split)
        scenario = build_scenario(
            episode_seed,
            split,
            self._atmosphere_sampling,
            self._config,
            self._vehicle,
            self._vehicle_sampler,
            self._wind_config,
            self._vehicle_randomization,
        )
        if "initial_state" in opts:
            scenario = dataclasses.replace(
                scenario, initial_state=_checked_initial_state(opts["initial_state"])
            )
        rngs = episode_rngs(episode_seed)
        self._scenario = scenario
        self._state = scenario.initial_state_array
        self._noise_rng = rngs["sensor_noise"]
        self._applied = np.array([scenario.vehicle.hover_throttle, 0.0])
        self._wind_fn = self._make_wind(scenario, split, rngs)
        self._steps = 0
        self._done = False
        self._outcome = None
        return self._observe(self._state), self._info(None)

    def step(
        self, action: ArrayLike
    ) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        if self._scenario is None or self._state is None:
            raise RuntimeError("step() called before reset()")
        if self._done:
            raise RuntimeError("step() called after the episode ended; call reset()")
        command = clip_action(action)
        applied = self._actuate(command)
        timing = self._config.timing
        scenario = self._scenario
        previous = self._state
        self._state = simulate_step(
            previous,
            applied,
            scenario.vehicle,
            scenario.atmosphere,
            timing.dt,
            timing.substeps,
            self._wind_fn,
        )
        advance = getattr(self._wind_fn, "advance", None)
        if advance is not None:
            advance(timing.dt)
        self._steps += 1
        self._outcome, touchdown = self._classify(previous, self._state)
        terminated = self._outcome in _TERMINAL_OUTCOMES
        truncated = self._outcome == "timeout"
        self._done = terminated or truncated
        reward = self._reward(self._state, command, touchdown)
        info = self._info(applied, touchdown)
        return self._observe(self._state), reward, terminated, truncated, info

    def _make_wind(
        self, scenario: Scenario, split: str, rngs: Mapping[str, np.random.Generator]
    ) -> WindFn | None:
        if self._wind_config is not None:
            return sample_wind_model(
                self._wind_config.choices(split),
                rngs["wind"],
                rngs["gusts"],
                rngs["turbulence"],
            )
        return None if self._wind_factory is None else self._wind_factory(scenario, rngs)

    def _wind_vector(self) -> NDArray[np.float64]:
        if self._wind_fn is None:
            return np.zeros(2)
        return np.array(self._wind_fn(float(self.state[Z])), dtype=np.float64)

    def _actuate(self, command: NDArray[np.float64]) -> NDArray[np.float64]:
        lag = self._config.actuator.lag_time_constant
        if not self._config.actuator.enabled:
            return command
        gain = -math.expm1(-self._config.timing.dt / lag)
        self._applied = self._applied + gain * (command - self._applied)
        return self._applied.copy()

    def _classify(
        self, previous: NDArray[np.float64], state: NDArray[np.float64]
    ) -> tuple[str | None, NDArray[np.float64] | None]:
        landing, limits = self._config.landing, self._config.limits
        if state[Z] <= 0.0:
            touchdown = touchdown_state(previous, state)
            soft = (
                abs(touchdown[X]) <= landing.pad_half_width
                and float(np.linalg.norm(touchdown[[VX, VZ]])) <= landing.soft_speed
                and abs(touchdown[THETA]) <= landing.tilt
                and abs(touchdown[OMEGA]) <= landing.rate
            )
            return ("success" if soft else "hard_touchdown"), touchdown
        if abs(state[THETA]) > limits.tilt_failure:
            return "tilt_limit", None
        if abs(state[X]) > limits.x_bound:
            return "out_of_bounds", None
        if self.time >= self._config.timing.t_max - _TIME_TOLERANCE:
            return "timeout", None
        return None, None

    def _reward(
        self,
        state: NDArray[np.float64],
        command: NDArray[np.float64],
        touchdown: NDArray[np.float64] | None,
    ) -> float:
        weights, landing = self._config.reward, self._config.landing
        hover = np.array([self.scenario.vehicle.hover_throttle, 0.0])
        velocity_error = np.linalg.norm(state[[VX, VZ]] - self._config.reference.velocity(state[Z]))
        cost = (
            weights.w_x * abs(state[X])
            + weights.w_v * velocity_error
            + weights.w_theta * abs(state[THETA])
            + weights.w_u * float(np.sum((command - hover) ** 2))
            + weights.w_c * self._violates_soft_limit(state)
        )
        reward = -self._config.timing.dt * float(cost)
        if self._outcome == "success":
            reward += weights.success_bonus
        elif self._outcome is not None:
            reward -= weights.failure_penalty
        if touchdown is not None:
            miss = min(abs(touchdown[X]) / landing.pad_half_width, _TOUCHDOWN_CAP)
            speed = float(np.linalg.norm(touchdown[[VX, VZ]]))
            reward -= (
                weights.touchdown_weight
                * (miss + min(speed / landing.soft_speed, _TOUCHDOWN_CAP))
                / 2.0
            )
        return reward

    def _violates_soft_limit(self, state: NDArray[np.float64]) -> bool:
        return bool(abs(state[THETA]) > self._config.limits.soft_tilt)

    def _observe(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        t_max = self._config.timing.t_max
        time_to_go = min(max((t_max - self.time) / t_max, 0.0), 1.0)
        return np.append(self._sensors.observe(state, self._noise_rng), time_to_go)

    def _info(
        self,
        applied: NDArray[np.float64] | None,
        touchdown: NDArray[np.float64] | None = None,
    ) -> dict[str, Any]:
        state = self.state
        return {
            "state": state,
            "time": self.time,
            "episode_seed": self.scenario.episode_seed,
            "split": self.scenario.split,
            "outcome": self._outcome,
            "soft_constraint_violation": self._violates_soft_limit(state),
            "touchdown_state": touchdown,
            "terminal_state": state.copy() if self._done else None,
            "action_applied": applied,
            "wind": self._wind_vector(),
            "wind_level": self.scenario.wind_level,
        }


def touchdown_state(
    previous: NDArray[np.float64], current: NDArray[np.float64]
) -> NDArray[np.float64]:
    fraction = np.clip(previous[Z] / (previous[Z] - current[Z]), 0.0, 1.0)
    return previous + fraction * (current - previous)


def _checked_initial_state(value: ArrayLike) -> tuple[float, ...]:
    state = as_state(value)
    if state[Z] <= 0.0:
        raise ValueError(f"initial_state must start above the ground, got z={state[Z]}")
    return tuple(float(item) for item in state)


def _load_into(
    kwargs: dict[str, Any],
    key: str,
    path: str | os.PathLike[str] | None,
    load: Callable[[str | os.PathLike[str]], Any],
) -> None:
    if path is None:
        return
    if key in kwargs:
        raise ValueError(f"pass either {key} or its config path, not both")
    kwargs[key] = load(path)


def make_env(
    split: str = "train", config_dir: str | os.PathLike[str] | None = None, **kwargs: Any
) -> DescentEnv:
    root = default_config_dir() if config_dir is None else Path(config_dir)
    wind_overridden = "wind_factory" in kwargs or "wind_config" in kwargs
    vehicle_overridden = "vehicle_sampler" in kwargs or "vehicle_randomization" in kwargs
    return DescentEnv.from_files(
        root / "env" / "default.yaml",
        root / "env" / "atmosphere.yaml",
        split,
        vehicle_path=root / "env" / "vehicle.yaml",
        wind_path=None if wind_overridden else root / "env" / "wind.yaml",
        vehicle_randomization_path=(
            None if vehicle_overridden else root / "env" / "vehicle_randomization.yaml"
        ),
        **kwargs,
    )
