from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aero_rlmpc.atmosphere import RelativeRange
from aero_rlmpc.dynamics import (
    VehicleParams,
    VehicleRandomizationConfig,
    VehicleSampling,
    load_vehicle_randomization,
    sample_vehicle,
    vehicle_randomization_from_config,
    vehicle_sampling_from_config,
)
from aero_rlmpc.utils import ConfigError, make_rng

FAST = settings(max_examples=30, deadline=None)
NOMINAL = VehicleParams()
SEEDS = range(300)
FIELDS = ("mass", "inertia", "drag_coefficient", "angular_damping")


def uniform(low: float, high: float) -> VehicleSampling:
    return VehicleSampling(*(RelativeRange(low, high),) * 4)


NOMINAL_SAMPLING = uniform(0.0, 0.0)
IN_RANGE = uniform(0.0, 0.2)
OOD = uniform(0.2, 0.4)

CONFIG: dict[str, Any] = {
    "presets": {
        "nominal": {name: {"max_magnitude": 0.0} for name in FIELDS},
        "ood": {name: {"min_magnitude": 0.2, "max_magnitude": 0.4} for name in FIELDS},
    },
    "splits": {"train": "nominal", "test": "ood"},
}


def draw(sampling: VehicleSampling, seed: int) -> VehicleParams:
    return sample_vehicle(make_rng(seed, "parameters"), sampling, NOMINAL)


def test_nominal_preset_returns_exactly_nominal() -> None:
    for seed in SEEDS:
        assert draw(NOMINAL_SAMPLING, seed) == NOMINAL


def test_in_range_deviations_within_twenty_percent_with_both_signs() -> None:
    deltas = {name: [] for name in FIELDS}
    for seed in SEEDS:
        vehicle = draw(IN_RANGE, seed)
        for name in FIELDS:
            delta = getattr(vehicle, name) / getattr(NOMINAL, name) - 1.0
            assert abs(delta) <= 0.2 + 1e-12
            deltas[name].append(delta)
    for name in FIELDS:
        assert min(deltas[name]) < -0.1
        assert max(deltas[name]) > 0.1


def test_ood_deviations_within_held_out_band() -> None:
    for seed in SEEDS:
        vehicle = draw(OOD, seed)
        for name in FIELDS:
            delta = getattr(vehicle, name) / getattr(NOMINAL, name) - 1.0
            assert 0.2 - 1e-12 <= abs(delta) <= 0.4 + 1e-12


def test_unrandomized_fields_are_kept() -> None:
    vehicle = draw(OOD, 3)
    assert (vehicle.gravity, vehicle.max_thrust, vehicle.max_torque) == (1.0, 2.0, 0.5)


def test_hover_throttle_stays_below_one_for_all_samples() -> None:
    for sampling in (IN_RANGE, OOD):
        for seed in SEEDS:
            assert draw(sampling, seed).hover_throttle < 1.0


def test_draw_order_is_mass_inertia_drag_damping() -> None:
    vehicle = draw(OOD, 12)
    rng = make_rng(12, "parameters")
    expected = {}
    for name in FIELDS:
        magnitude = rng.uniform(0.2, 0.4)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        expected[name] = getattr(NOMINAL, name) * (1.0 + sign * magnitude)
    assert {name: getattr(vehicle, name) for name in FIELDS} == expected


def test_always_consumes_eight_draws() -> None:
    for sampling in (NOMINAL_SAMPLING, IN_RANGE, OOD):
        used, reference = make_rng(5, "parameters"), make_rng(5, "parameters")
        sample_vehicle(used, sampling, NOMINAL)
        reference.random(8)
        assert used.random() == reference.random()


def test_scales_with_a_non_default_nominal() -> None:
    nominal = VehicleParams(mass=1.2, inertia=0.8, drag_coefficient=0.5, max_thrust=3.0)
    vehicle = sample_vehicle(make_rng(1, "parameters"), IN_RANGE, nominal)
    assert abs(vehicle.mass / 1.2 - 1.0) <= 0.2 + 1e-12
    assert abs(vehicle.inertia / 0.8 - 1.0) <= 0.2 + 1e-12
    assert vehicle.max_thrust == 3.0


def test_deterministic_and_seed_sensitive() -> None:
    assert draw(IN_RANGE, 4) == draw(IN_RANGE, 4)
    assert draw(IN_RANGE, 4) != draw(IN_RANGE, 5)


@FAST
@given(st.integers(0, 2**63 - 1))
def test_any_seed_produces_valid_vehicle(seed: int) -> None:
    vehicle = draw(OOD, seed)
    assert isinstance(vehicle, VehicleParams)
    assert vehicle.hover_throttle < 1.0


def test_sampling_is_frozen_and_validated() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        IN_RANGE.mass = RelativeRange()  # type: ignore[misc]
    with pytest.raises(TypeError, match="RelativeRange"):
        VehicleSampling(0.2, RelativeRange(), RelativeRange(), RelativeRange())  # type: ignore[arg-type]
    for name in FIELDS:
        bad = {key: RelativeRange() for key in FIELDS} | {name: RelativeRange(0.0, 1.0)}
        with pytest.raises(ValueError, match=name):
            VehicleSampling(**bad)


TIGHT = dataclasses.replace(NOMINAL, max_thrust=1.5)


def test_rejects_ranges_that_could_make_hover_throttle_reach_one() -> None:
    heavy = dataclasses.replace(NOMINAL_SAMPLING, mass=RelativeRange(0.0, 0.5))
    with pytest.raises(ValueError, match="hover throttle"):
        sample_vehicle(make_rng(0, "parameters"), heavy, TIGHT)
    with pytest.raises(ValueError, match="hover throttle"):
        heavy.check_nominal(TIGHT)
    heavy.check_nominal(dataclasses.replace(TIGHT, max_thrust=1.6))
    dataclasses.replace(heavy, mass=RelativeRange(0.0, 0.49)).check_nominal(TIGHT)


def test_rejection_does_not_consume_randomness() -> None:
    heavy = dataclasses.replace(NOMINAL_SAMPLING, mass=RelativeRange(0.0, 0.5))
    used, reference = make_rng(0, "parameters"), make_rng(0, "parameters")
    with pytest.raises(ValueError):
        sample_vehicle(used, heavy, TIGHT)
    assert used.random() == reference.random()


def test_randomization_config_lookup_and_immutability() -> None:
    config = VehicleRandomizationConfig({"a": IN_RANGE, "b": OOD}, {"train": "a", "x": "b"})
    assert config.sampling_for("train") is IN_RANGE
    assert config.sampling_for("x") is OOD
    with pytest.raises(TypeError):
        config.presets["c"] = OOD  # type: ignore[index]
    with pytest.raises(TypeError):
        config.splits["y"] = "a"  # type: ignore[index]
    with pytest.raises(ValueError, match="no vehicle preset"):
        config.sampling_for("zzz")


def test_randomization_config_check_nominal_covers_every_preset() -> None:
    config = VehicleRandomizationConfig(
        {"ok": IN_RANGE, "heavy": dataclasses.replace(IN_RANGE, mass=RelativeRange(0.0, 0.5))},
        {"train": "ok"},
    )
    with pytest.raises(ValueError, match="hover throttle"):
        config.check_nominal(TIGHT)
    VehicleRandomizationConfig({"ok": IN_RANGE, "ood": OOD}, {"train": "ok"}).check_nominal(NOMINAL)


@pytest.mark.parametrize(
    "presets, splits",
    [
        ({}, {"a": "p"}),
        ({"p": IN_RANGE}, {}),
        ({"p": IN_RANGE}, {"a": "missing"}),
    ],
)
def test_randomization_config_rejects_inconsistent_values(
    presets: dict[str, VehicleSampling], splits: dict[str, str]
) -> None:
    with pytest.raises(ValueError):
        VehicleRandomizationConfig(presets, splits)


def test_randomization_config_rejects_non_sampling() -> None:
    with pytest.raises(TypeError, match="VehicleSampling"):
        VehicleRandomizationConfig({"p": 0.2}, {"a": "p"})  # type: ignore[dict-item]


def mutated(mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    config = copy.deepcopy(CONFIG)
    mutate(config)
    return config


def _assign(*path_and_value: object) -> Callable[[dict[str, Any]], None]:
    *path, value = path_and_value

    def mutate(config: dict[str, Any]) -> None:
        node = config
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return mutate


def _delete(*path: str) -> Callable[[dict[str, Any]], None]:
    def mutate(config: dict[str, Any]) -> None:
        node = config
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]

    return mutate


def test_from_config_builds_presets_and_splits() -> None:
    config = vehicle_randomization_from_config(CONFIG)
    assert config.presets["nominal"] == NOMINAL_SAMPLING
    assert config.presets["ood"] == OOD
    assert config.sampling_for("test") == OOD


BAD_CONFIGS = [
    pytest.param(_delete("presets"), id="missing-presets"),
    pytest.param(_delete("splits"), id="missing-splits"),
    pytest.param(_assign("extra", 1), id="unknown-section"),
    pytest.param(_assign("presets", {}), id="no-presets"),
    pytest.param(_assign("presets", [1]), id="presets-not-mapping"),
    pytest.param(_assign("presets", "nominal", 3), id="preset-not-mapping"),
    pytest.param(_delete("presets", "nominal", "mass"), id="missing-field"),
    pytest.param(
        _assign("presets", "nominal", "extra", {"max_magnitude": 0.0}), id="unknown-field"
    ),
    pytest.param(_assign("presets", "ood", "mass", {"max_magnitude": 1.0}), id="magnitude-one"),
    pytest.param(_assign("presets", "ood", "mass", {"max_magnitude": -0.1}), id="negative"),
    pytest.param(_assign("presets", "ood", "mass", 0.2), id="range-scalar"),
    pytest.param(_assign("presets", "ood", "mass", {}), id="range-missing-max"),
    pytest.param(_assign("presets", "ood", "mass", {"max_magnitude": "a"}), id="range-string"),
    pytest.param(_assign("splits", {}), id="no-splits"),
    pytest.param(_assign("splits", [1]), id="splits-not-mapping"),
    pytest.param(_assign("splits", "train", 3), id="split-not-string"),
    pytest.param(_assign("splits", "train", "missing"), id="split-unknown-preset"),
]


@pytest.mark.parametrize("mutate", BAD_CONFIGS)
def test_from_config_rejects_malformed(mutate: Callable[[dict[str, Any]], None]) -> None:
    with pytest.raises(ConfigError, match="broken"):
        vehicle_randomization_from_config(mutated(mutate), "broken")


def test_from_config_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError, match="vehicle_randomization"):
        vehicle_randomization_from_config([1.0])  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="broken"):
        vehicle_sampling_from_config([1.0], "broken")  # type: ignore[arg-type]


def test_repository_yaml_matches_specification(repo_root: Path) -> None:
    path = repo_root / "configs" / "env" / "vehicle_randomization.yaml"
    assert path.read_text(encoding="utf-8").splitlines()[0] == (
        "# Provisional normalized values; not validated physical data. "
        "See docs/SPECIFICATION.md §5.3."
    )
    config = load_vehicle_randomization(path)
    assert dict(config.presets) == {"nominal": NOMINAL_SAMPLING, "in_range": IN_RANGE, "ood": OOD}
    assert dict(config.splits) == {
        "train": "in_range",
        "validation": "in_range",
        "id_test": "in_range",
        "ood_wind": "in_range",
        "ood_atmos": "in_range",
        "ood_combined": "ood",
        "calm_nominal": "nominal",
    }
    config.check_nominal(NOMINAL)


def test_load_from_yaml_text(tmp_yaml: Callable[..., Path], repo_root: Path) -> None:
    text = (repo_root / "configs" / "env" / "vehicle_randomization.yaml").read_text(
        encoding="utf-8"
    )
    config = load_vehicle_randomization(tmp_yaml(text.replace("ood_combined: ood", "id_test: ood")))
    assert config.sampling_for("id_test") == OOD


@pytest.mark.parametrize(
    "text", ["foo: 1", "vehicle_randomization: 3", "vehicle_randomization: {}", ""]
)
def test_load_rejects_malformed(tmp_yaml: Callable[..., Path], text: str) -> None:
    with pytest.raises(ConfigError):
        load_vehicle_randomization(tmp_yaml(text))


def test_load_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_vehicle_randomization(tmp_path / "absent.yaml")
