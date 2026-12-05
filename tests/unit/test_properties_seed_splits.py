from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aero_rlmpc.utils import ConfigError, check_disjoint, load_seed_splits, validate_seed

PROFILE = settings(max_examples=150, deadline=None, suppress_health_check=list(HealthCheck))
ranges = st.builds(
    lambda start, count: range(start, start + count),
    st.integers(0, 60),
    st.integers(1, 25),
)
named_ranges = st.dictionaries(st.sampled_from("abcdef"), ranges, min_size=2, max_size=6)


def overlapping(named: dict[str, range]) -> bool:
    seen: set[int] = set()
    for seeds in named.values():
        if seen & set(seeds):
            return True
        seen |= set(seeds)
    return False


def load(named: dict[str, range]) -> dict[str, range]:
    document = {"seed_splits": {k: {"start": r.start, "count": len(r)} for k, r in named.items()}}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "splits.yaml"
        path.write_text(yaml.safe_dump(document), encoding="utf-8")
        return load_seed_splits(path)


@PROFILE
@given(named_ranges)
def test_disjointness_check_agrees_with_set_intersection(named: dict[str, range]) -> None:
    if overlapping(named):
        with pytest.raises(ValueError, match="overlap"):
            check_disjoint(named)
    else:
        check_disjoint(named)


@PROFILE
@given(named_ranges)
def test_split_loader_accepts_exactly_the_disjoint_configurations(named: dict[str, range]) -> None:
    if overlapping(named):
        with pytest.raises(ConfigError, match="overlap"):
            load(named)
    else:
        assert load(named) == named


@PROFILE
@given(st.integers(2**63 - 30, 2**63 + 30), st.integers(1, 30))
def test_every_seed_of_an_accepted_split_is_a_valid_seed(start: int, count: int) -> None:
    try:
        loaded = load({"edge": range(start, start + count)})
    except ConfigError:
        assert start < 0 or start + count - 1 >= 2**63 or start >= 2**63
    else:
        assert all(validate_seed(seed) == seed for seed in (loaded["edge"][0], loaded["edge"][-1]))


def test_shipped_splits_are_disjoint_and_valid(repo_root: Path) -> None:
    splits = load_seed_splits(repo_root / "configs" / "env" / "splits.yaml")
    check_disjoint(splits)
    for seeds in splits.values():
        validate_seed(seeds[0])
        validate_seed(seeds[-1])
