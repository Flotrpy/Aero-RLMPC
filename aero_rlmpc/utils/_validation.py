from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import Any, TypeVar

from aero_rlmpc.utils.config import ConfigError

_T = TypeVar("_T")


def as_mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def check_keys(
    section: Mapping[str, Any],
    where: str,
    required: Collection[str],
    optional: Collection[str] = (),
) -> None:
    missing = sorted(set(required) - set(section))
    if missing:
        raise ConfigError(f"{where}: missing keys {missing}")
    unknown = sorted(set(section) - set(required) - set(optional))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")


def as_number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{where} must be a number, got {value!r}")
    return float(value)


def validated(where: str, build: Callable[[], _T]) -> _T:
    try:
        return build()
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def as_integer(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer, got {value!r}")
    return value


def as_bool(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{where} must be a boolean, got {value!r}")
    return value


def as_string(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{where} must be a string, got {value!r}")
    return value
