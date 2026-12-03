from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from aero_rlmpc.atmosphere.density import require_finite
from aero_rlmpc.utils._validation import as_integer, as_mapping, as_number, check_keys, validated
from aero_rlmpc.utils.config import ConfigError, load_yaml

MPC_FILE = Path("controllers") / "mpc.yaml"
ENV_FILE = Path("env") / "default.yaml"
VEHICLE_FILE = Path("env") / "vehicle.yaml"
ATMOSPHERE_FILE = Path("env") / "atmosphere.yaml"
_KEYS = ("horizon", "actuator_lag", "max_thrust", "drag_scale", "density_scale")


def _positive(name: str, value: object) -> float:
    number = require_finite(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive, got {number}")
    return number


@dataclass(frozen=True)
class ConfigOverrides:
    horizon: int | None = None
    actuator_lag: float | None = None
    max_thrust: float | None = None
    drag_scale: float | None = None
    density_scale: float | None = None

    def __post_init__(self) -> None:
        if self.horizon is not None:
            if isinstance(self.horizon, bool) or not isinstance(self.horizon, int):
                raise TypeError(f"horizon must be an integer, got {type(self.horizon).__name__}")
            if self.horizon < 1:
                raise ValueError(f"horizon must be at least 1, got {self.horizon}")
        if self.actuator_lag is not None:
            lag = require_finite("actuator_lag", self.actuator_lag)
            if lag < 0.0:
                raise ValueError(f"actuator_lag must be non-negative, got {lag}")
            object.__setattr__(self, "actuator_lag", lag)
        for name in ("max_thrust", "drag_scale", "density_scale"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _positive(name, value))

    @property
    def is_default(self) -> bool:
        return all(getattr(self, item.name) is None for item in fields(self))

    def to_mapping(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in _KEYS if getattr(self, name) is not None}


def overrides_from_config(mapping: Mapping[str, Any], name: str = "overrides") -> ConfigOverrides:
    def build() -> ConfigOverrides:
        section = as_mapping(mapping, "overrides")
        check_keys(section, "overrides", (), _KEYS)
        values: dict[str, Any] = {}
        if "horizon" in section:
            values["horizon"] = as_integer(section["horizon"], "overrides.horizon")
        for key in _KEYS[1:]:
            if key in section:
                values[key] = as_number(section[key], f"overrides.{key}")
        return ConfigOverrides(**values)

    return validated(name, build)


def _constant(value: Any) -> Callable[[Any], Any]:
    return lambda _: value


def _scaled(scale: float) -> Callable[[Any], Any]:
    return lambda value: value * scale


def _edit(path: Path, keys: tuple[str, ...], update: Callable[[Any], Any]) -> None:
    document = load_yaml(path)
    node: Any = document
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = update(node[keys[-1]])
    with open(path, "w", encoding="utf-8", newline="") as handle:
        yaml.safe_dump(document, handle, sort_keys=False)


def _edits(overrides: ConfigOverrides) -> list[tuple[Path, tuple[str, ...], Callable[[Any], Any]]]:
    edits: list[tuple[Path, tuple[str, ...], Callable[[Any], Any]]] = []
    if overrides.horizon is not None:
        edits.append((MPC_FILE, ("mpc", "horizon"), _constant(overrides.horizon)))
    if overrides.actuator_lag is not None:
        edits.append(
            (ENV_FILE, ("env", "actuator", "lag_time_constant"), _constant(overrides.actuator_lag))
        )
    if overrides.max_thrust is not None:
        edits.append((VEHICLE_FILE, ("vehicle", "max_thrust"), _constant(overrides.max_thrust)))
    if overrides.drag_scale is not None:
        edits.append((VEHICLE_FILE, ("vehicle", "drag_coefficient"), _scaled(overrides.drag_scale)))
    if overrides.density_scale is not None:
        edits.append(
            (
                ATMOSPHERE_FILE,
                ("atmosphere", "nominal", "surface_density"),
                _scaled(overrides.density_scale),
            )
        )
    return edits


def overlay_config_dir(
    base_dir: str | os.PathLike[str],
    target_dir: str | os.PathLike[str],
    overrides: ConfigOverrides,
) -> Path:
    """Return a configuration directory with the overrides applied.

    Default overrides return ``base_dir`` itself and write nothing, so unmodified runs read
    exactly the shipped files. Otherwise ``base_dir`` is copied to ``target_dir`` and only the
    overridden values change; ``horizon`` edits the MPC weights file, ``actuator_lag`` the
    environment file, ``max_thrust`` and ``drag_scale`` the vehicle file and ``density_scale``
    the nominal surface density of the atmosphere file. The scales multiply the nominal value.
    Controllers loaded from ``base_dir`` keep nominal knowledge while an environment built
    from ``target_dir`` uses the modified plant.
    """
    if not isinstance(overrides, ConfigOverrides):
        raise TypeError(f"overrides must be ConfigOverrides, got {type(overrides).__name__}")
    base = Path(base_dir)
    if overrides.is_default:
        return base
    target = Path(target_dir)
    if not base.is_dir():
        raise ConfigError(f"config directory not found: {base}")
    if target.resolve() == base.resolve():
        raise ValueError("target_dir must differ from base_dir")
    shutil.copytree(base, target, dirs_exist_ok=True)
    for relative, keys, update in _edits(overrides):
        _edit(target / relative, keys, update)
    return target
