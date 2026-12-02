from __future__ import annotations

from aero_rlmpc.atmosphere.density import require_finite


def require_positive(name: str, value: object) -> float:
    number = require_finite(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive, got {number}")
    return number


def require_non_negative(name: str, value: object) -> float:
    number = require_finite(name, value)
    if number < 0.0:
        raise ValueError(f"{name} must be non-negative, got {number}")
    return number
