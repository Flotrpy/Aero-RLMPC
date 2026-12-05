from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

DEFAULT_STREAMS: tuple[str, ...] = (
    "initial_state",
    "parameters",
    "turbulence",
    "gusts",
    "sensor_noise",
    "wind",
)

_MAX_SEED = 2**63


def validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    value = int(seed)
    if not 0 <= value < _MAX_SEED:
        raise ValueError(f"seed must satisfy 0 <= seed < 2**63, got {value}")
    return value


def stream_key(name: str) -> int:
    if not isinstance(name, str):
        raise TypeError(f"stream name must be a string, got {type(name).__name__}")
    if not name:
        raise ValueError("stream name must be non-empty")
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "big")


def make_seed_sequence(seed: int, stream: str) -> np.random.SeedSequence:
    return np.random.SeedSequence(entropy=validate_seed(seed), spawn_key=(stream_key(stream),))


def make_rng(seed: int, stream: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(make_seed_sequence(seed, stream)))


def episode_rngs(
    seed: int, streams: Iterable[str] = DEFAULT_STREAMS
) -> dict[str, np.random.Generator]:
    names = list(streams)
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate stream names: {duplicates}")
    return {name: make_rng(seed, name) for name in names}


def seed_everything(seed: int, *, deterministic_torch: bool = False) -> None:
    value = validate_seed(seed)
    random.seed(value)
    np.random.seed(value % 2**32)  # noqa: NPY002
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(value)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)


def seed_range(start: int, count: int) -> range:
    first = validate_seed(start)
    if isinstance(count, bool) or not isinstance(count, int | np.integer):
        raise TypeError(f"count must be an integer, got {type(count).__name__}")
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    last = validate_seed(first + int(count) - 1)
    return range(first, last + 1)


def check_disjoint(named: Mapping[str, range]) -> None:
    items = list(named.items())
    for index, (first_name, first) in enumerate(items):
        for second_name, second in items[index + 1 :]:
            low = max(first.start, second.start)
            high = min(first.stop, second.stop)
            if low < high:
                raise ValueError(
                    f"seed ranges {first_name!r} and {second_name!r} overlap on {low}..{high - 1}"
                )
