from __future__ import annotations

import os
from typing import Any

from aero_rlmpc.utils.config import ConfigError, load_config
from aero_rlmpc.utils.seeding import check_disjoint, seed_range


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def load_seed_splits(path: str | os.PathLike[str]) -> dict[str, range]:
    section = load_config(path).get("seed_splits")
    if not isinstance(section, dict) or not section:
        raise ConfigError("'seed_splits' must be a non-empty mapping")
    splits: dict[str, range] = {}
    for name, entry in section.items():
        if not isinstance(entry, dict):
            raise ConfigError(f"seed split {name!r} must be a mapping with start and count")
        start, count = entry.get("start"), entry.get("count")
        if not _is_int(start) or start < 0:
            raise ConfigError(f"seed split {name!r}: start must be an integer >= 0")
        if not _is_int(count) or count <= 0:
            raise ConfigError(f"seed split {name!r}: count must be an integer > 0")
        try:
            splits[str(name)] = seed_range(start, count)
        except ValueError as exc:
            raise ConfigError(f"seed split {name!r}: {exc}") from exc
    try:
        check_disjoint(splits)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return splits
