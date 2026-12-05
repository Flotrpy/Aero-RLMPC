from pathlib import Path

import pytest

from aero_rlmpc.utils import ConfigError, load_seed_splits

EXPECTED = {
    "train": range(0, 10),
    "validation": range(50000, 50050),
    "id_test": range(100000, 100200),
    "ood_wind": range(200000, 200200),
    "ood_atmos": range(300000, 300200),
    "ood_combined": range(400000, 400200),
    "calm_nominal": range(500000, 500050),
}


@pytest.fixture
def splits(repo_root: Path) -> dict[str, range]:
    return load_seed_splits(repo_root / "configs" / "env" / "splits.yaml")


def test_groups_and_ranges(splits: dict[str, range]) -> None:
    assert splits == EXPECTED
    assert list(splits) == list(EXPECTED)


def test_sizes(splits: dict[str, range]) -> None:
    assert {name: len(seeds) for name, seeds in splits.items()} == {
        "train": 10,
        "validation": 50,
        "id_test": 200,
        "ood_wind": 200,
        "ood_atmos": 200,
        "ood_combined": 200,
        "calm_nominal": 50,
    }


def test_pairwise_disjoint(splits: dict[str, range]) -> None:
    pools = [set(seeds) for seeds in splits.values()]
    assert len(set().union(*pools)) == sum(len(pool) for pool in pools)


def test_overlap_raises(tmp_yaml) -> None:
    path = tmp_yaml(
        """
        seed_splits:
          a: {start: 0, count: 10}
          b: {start: 5, count: 10}
        """
    )
    with pytest.raises(ConfigError, match="overlap"):
        load_seed_splits(path)


@pytest.mark.parametrize(
    "body",
    [
        "other: 1",
        "seed_splits: []",
        "seed_splits: {}",
        "seed_splits: {a: 5}",
        "seed_splits: {a: {count: 3}}",
        "seed_splits: {a: {start: 0}}",
        "seed_splits: {a: {start: -1, count: 3}}",
        "seed_splits: {a: {start: 0, count: 0}}",
        "seed_splits: {a: {start: 0.5, count: 3}}",
        "seed_splits: {a: {start: 0, count: '3'}}",
        "seed_splits: {a: {start: true, count: 3}}",
        "seed_splits: {a: {start: 0, count: true}}",
    ],
)
def test_malformed_entries(tmp_yaml, body: str) -> None:
    with pytest.raises(ConfigError):
        load_seed_splits(tmp_yaml(body))


def test_range_beyond_the_seed_limit_is_a_config_error(tmp_yaml) -> None:
    path = tmp_yaml(f"seed_splits: {{a: {{start: {2**63 - 2}, count: 5}}}}")
    with pytest.raises(ConfigError, match="seed split 'a'"):
        load_seed_splits(path)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_seed_splits(tmp_path / "missing.yaml")
