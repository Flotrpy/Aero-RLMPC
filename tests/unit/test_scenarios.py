from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aero_rlmpc.atmosphere import (
    AtmosphereParams,
    AtmosphereSampling,
    RelativeRange,
    WindConfig,
    WindLevel,
    load_atmosphere_presets,
    load_wind_config,
    sample_atmosphere,
    sample_wind_level,
)
from aero_rlmpc.dynamics import (
    VehicleParams,
    VehicleRandomizationConfig,
    VehicleSampling,
    load_vehicle_randomization,
    sample_vehicle,
)
from aero_rlmpc.envs import (
    SPLIT_ATMOSPHERE_PRESET,
    EnvConfig,
    InitialStateBox,
    Scenario,
    build_scenario,
    check_split_coverage,
    sample_initial_state,
    split_episode_seeds,
)
from aero_rlmpc.utils import episode_rngs, load_seed_splits, make_rng

CONFIG = EnvConfig()
SEEDS = range(300)
REPO = Path(__file__).resolve().parents[2]
PRESETS = load_atmosphere_presets(REPO / "configs" / "env" / "atmosphere.yaml")[1]
WIND = load_wind_config(REPO / "configs" / "env" / "wind.yaml")
VEHICLE = load_vehicle_randomization(REPO / "configs" / "env" / "vehicle_randomization.yaml")


@pytest.fixture(scope="module")
def presets() -> dict[str, AtmosphereSampling]:
    return PRESETS


@pytest.fixture(scope="module")
def splits() -> dict[str, range]:
    return load_seed_splits(REPO / "configs" / "env" / "splits.yaml")


def test_initial_state_inside_box_over_many_seeds() -> None:
    box = CONFIG.initial_state
    for seed in SEEDS:
        state = sample_initial_state(make_rng(seed, "initial_state"), box)
        assert state.shape == (6,)
        assert np.all(state >= box.low)
        assert np.all(state <= box.high)
        assert state[5] == 0.0


def test_initial_state_covers_box() -> None:
    box = CONFIG.initial_state
    states = np.array([sample_initial_state(make_rng(s, "initial_state"), box) for s in SEEDS])
    span = box.high - box.low
    assert np.all(states.min(axis=0)[:5] < box.low[:5] + 0.1 * span[:5])
    assert np.all(states.max(axis=0)[:5] > box.high[:5] - 0.1 * span[:5])


def test_initial_state_draw_order() -> None:
    box = CONFIG.initial_state
    state = sample_initial_state(make_rng(4, "initial_state"), box)
    rng = make_rng(4, "initial_state")
    expected = [
        rng.uniform(*getattr(box, name)) for name in ("x", "z", "vx", "vz", "theta", "omega")
    ]
    assert state.tolist() == expected


def test_initial_state_always_draws_six_uniforms() -> None:
    narrow = InitialStateBox(
        x=(0.0, 0.0), z=(2.0, 2.0), vx=(0.0, 0.0), vz=(-0.5, -0.5), theta=(0.0, 0.0)
    )
    used, reference = make_rng(8, "initial_state"), make_rng(8, "initial_state")
    state = sample_initial_state(used, narrow)
    reference.random(6)
    assert used.random() == reference.random()
    assert state.tolist() == [0.0, 2.0, 0.0, -0.5, 0.0, 0.0]


def test_same_episode_seed_gives_identical_scenario(presets: dict[str, AtmosphereSampling]) -> None:
    for split in SPLIT_ATMOSPHERE_PRESET:
        first = build_scenario(1234, split, presets, CONFIG)
        second = build_scenario(1234, split, presets, CONFIG)
        assert first == second
        assert first.initial_state == second.initial_state


def test_scenario_independent_of_other_streams(presets: dict[str, AtmosphereSampling]) -> None:
    expected = build_scenario(77, "train", presets, CONFIG)
    rngs = episode_rngs(77)
    rngs["sensor_noise"].standard_normal(100)
    rngs["turbulence"].standard_normal(100)
    assert build_scenario(77, "train", presets, CONFIG) == expected


def test_different_seeds_differ(presets: dict[str, AtmosphereSampling]) -> None:
    scenarios = {build_scenario(seed, "train", presets, CONFIG).initial_state for seed in range(50)}
    assert len(scenarios) == 50
    first = build_scenario(1, "train", presets, CONFIG)
    assert first.atmosphere != build_scenario(2, "train", presets, CONFIG).atmosphere


def test_scenario_records_seed_split_and_vehicle(presets: dict[str, AtmosphereSampling]) -> None:
    vehicle = VehicleParams(mass=1.1)
    scenario = build_scenario(5, "id_test", presets, CONFIG, vehicle)
    assert (scenario.episode_seed, scenario.split, scenario.vehicle) == (5, "id_test", vehicle)
    assert build_scenario(5, "id_test", presets, CONFIG).vehicle == VehicleParams()


def test_split_preset_mapping() -> None:
    assert dict(SPLIT_ATMOSPHERE_PRESET) == {
        "train": "train",
        "validation": "train",
        "id_test": "train",
        "ood_wind": "train",
        "ood_atmos": "ood_atmos",
        "ood_combined": "ood_combined",
        "calm_nominal": "nominal",
    }
    with pytest.raises(TypeError):
        SPLIT_ATMOSPHERE_PRESET["train"] = "nominal"  # type: ignore[index]


def test_split_mapping_covers_every_seed_split(splits: dict[str, range]) -> None:
    assert set(SPLIT_ATMOSPHERE_PRESET) == set(splits)


def test_calm_nominal_has_nominal_atmosphere_without_layers(
    presets: dict[str, AtmosphereSampling],
) -> None:
    for seed in SEEDS:
        scenario = build_scenario(seed, "calm_nominal", presets, CONFIG)
        assert scenario.atmosphere == AtmosphereParams()
        assert scenario.atmosphere.layers == ()


def test_train_splits_use_train_atmosphere(presets: dict[str, AtmosphereSampling]) -> None:
    for split in ("train", "validation", "id_test", "ood_wind"):
        for seed in range(50):
            atmosphere = build_scenario(seed, split, presets, CONFIG).atmosphere
            assert abs(atmosphere.surface_density - 1.0) <= 0.2 + 1e-12
            assert abs(atmosphere.scale_height - 1.0) <= 0.2 + 1e-12
            assert len(atmosphere.layers) <= 2


@pytest.mark.parametrize("split", ["ood_atmos", "ood_combined"])
def test_ood_atmosphere_deviations_within_held_out_range(
    presets: dict[str, AtmosphereSampling], split: str
) -> None:
    for seed in SEEDS:
        atmosphere = build_scenario(seed, split, presets, CONFIG).atmosphere
        assert 0.2 - 1e-12 <= abs(atmosphere.surface_density - 1.0) <= 0.4 + 1e-12
        assert 0.2 - 1e-12 <= abs(atmosphere.scale_height - 1.0) <= 0.4 + 1e-12
        assert 1 <= len(atmosphere.layers) <= 3
        for layer in atmosphere.layers:
            assert 0.2 <= abs(layer.amplitude) <= 0.4


def test_splits_sharing_a_preset_share_atmosphere_for_equal_seed(
    presets: dict[str, AtmosphereSampling],
) -> None:
    assert (
        build_scenario(9, "train", presets, CONFIG).atmosphere
        == build_scenario(9, "ood_wind", presets, CONFIG).atmosphere
    )


def test_unknown_split_raises(presets: dict[str, AtmosphereSampling]) -> None:
    with pytest.raises(ValueError, match="unknown split"):
        build_scenario(1, "bogus", presets, CONFIG)


def test_missing_preset_raises(presets: dict[str, AtmosphereSampling]) -> None:
    partial = {name: value for name, value in presets.items() if name != "ood_atmos"}
    with pytest.raises(ValueError, match="ood_atmos"):
        build_scenario(1, "ood_atmos", partial, CONFIG)


@pytest.mark.parametrize("seed", [-1, 2**63, 1.5, True, "1"])
def test_invalid_episode_seed_raises(presets: dict[str, AtmosphereSampling], seed: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        build_scenario(seed, "train", presets, CONFIG)  # type: ignore[arg-type]


def test_vehicle_sampler_hook_receives_parameters_stream(
    presets: dict[str, AtmosphereSampling],
) -> None:
    def sampler(rng: np.random.Generator, nominal: VehicleParams) -> VehicleParams:
        return dataclasses.replace(nominal, mass=nominal.mass * (1.0 + rng.uniform(-0.2, 0.2)))

    first = build_scenario(3, "train", presets, CONFIG, vehicle_sampler=sampler)
    second = build_scenario(3, "train", presets, CONFIG, vehicle_sampler=sampler)
    plain = build_scenario(3, "train", presets, CONFIG)
    assert first == second
    assert first.vehicle != VehicleParams()
    assert 0.8 <= first.vehicle.mass <= 1.2
    assert (first.initial_state, first.atmosphere) == (plain.initial_state, plain.atmosphere)


def test_scenario_validation() -> None:
    state = (0.0, 2.0, 0.0, -0.5, 0.0, 0.0)
    scenario = Scenario(np.int64(3), None, state, AtmosphereParams(), VehicleParams())  # type: ignore[arg-type]
    assert type(scenario.episode_seed) is int
    assert scenario.split is None
    assert scenario.initial_state_array.tolist() == list(state)
    with pytest.raises(AttributeError):
        scenario.split = "train"  # type: ignore[misc]
    with pytest.raises(ValueError):
        Scenario(-1, None, state, AtmosphereParams(), VehicleParams())
    with pytest.raises(ValueError):
        Scenario(1, None, state[:5], AtmosphereParams(), VehicleParams())
    with pytest.raises(ValueError):
        Scenario(1, None, (float("nan"), *state[1:]), AtmosphereParams(), VehicleParams())
    with pytest.raises(TypeError):
        Scenario(1, None, state, "air", VehicleParams())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Scenario(1, None, state, AtmosphereParams(), "car")  # type: ignore[arg-type]


def test_split_episode_seeds(splits: dict[str, range]) -> None:
    assert split_episode_seeds("id_test", splits) == range(100000, 100200)
    assert split_episode_seeds("calm_nominal", splits) == range(500000, 500050)
    with pytest.raises(ValueError, match="unknown split"):
        split_episode_seeds("nope", splits)


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 2**63 - 1), st.sampled_from(sorted(SPLIT_ATMOSPHERE_PRESET)))
def test_any_seed_builds_deterministic_valid_scenario(seed: int, split: str) -> None:
    first = build_scenario(seed, split, PRESETS, CONFIG)
    assert first == build_scenario(seed, split, PRESETS, CONFIG)
    state = first.initial_state_array
    assert np.all(state >= CONFIG.initial_state.low)
    assert np.all(state <= CONFIG.initial_state.high)


def test_scenario_defaults_to_no_wind_level_and_validates_it() -> None:
    state = (0.0, 2.0, 0.0, -0.5, 0.0, 0.0)
    assert Scenario(1, None, state, AtmosphereParams(), VehicleParams()).wind_level is None
    scenario = Scenario(1, None, state, AtmosphereParams(), VehicleParams(), "severe")
    assert scenario.wind_level == "severe"
    assert scenario != Scenario(1, None, state, AtmosphereParams(), VehicleParams())
    with pytest.raises(TypeError, match="wind_level"):
        Scenario(1, None, state, AtmosphereParams(), VehicleParams(), 3)  # type: ignore[arg-type]


def test_build_scenario_without_configs_has_no_wind_level(
    presets: dict[str, AtmosphereSampling],
) -> None:
    assert build_scenario(1, "train", presets, CONFIG).wind_level is None


def test_build_scenario_wind_level_uses_first_wind_draw(
    presets: dict[str, AtmosphereSampling],
) -> None:
    for split in SPLIT_ATMOSPHERE_PRESET:
        for seed in range(30):
            scenario = build_scenario(seed, split, presets, CONFIG, wind_config=WIND)
            expected = sample_wind_level(make_rng(seed, "wind"), WIND.choices(split))
            assert scenario.wind_level == expected.name


def test_build_scenario_vehicle_randomization_draws_after_atmosphere(
    presets: dict[str, AtmosphereSampling],
) -> None:
    scenario = build_scenario(9, "ood_combined", presets, CONFIG, vehicle_randomization=VEHICLE)
    rng = make_rng(9, "parameters")
    expected_atmosphere = sample_atmosphere(rng, presets["ood_combined"])
    expected_vehicle = sample_vehicle(rng, VEHICLE.sampling_for("ood_combined"), VehicleParams())
    assert scenario.atmosphere == expected_atmosphere
    assert scenario.vehicle == expected_vehicle
    plain = build_scenario(9, "ood_combined", presets, CONFIG)
    assert (plain.initial_state, plain.atmosphere) == (scenario.initial_state, scenario.atmosphere)


def test_build_scenario_calm_nominal_keeps_nominal_vehicle(
    presets: dict[str, AtmosphereSampling],
) -> None:
    scenario = build_scenario(
        4, "calm_nominal", presets, CONFIG, wind_config=WIND, vehicle_randomization=VEHICLE
    )
    assert scenario.vehicle == VehicleParams()
    assert scenario.wind_level == "calm"


def test_build_scenario_rejects_sampler_and_randomization_together(
    presets: dict[str, AtmosphereSampling],
) -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_scenario(
            1,
            "train",
            presets,
            CONFIG,
            vehicle_sampler=lambda rng, nominal: nominal,
            vehicle_randomization=VEHICLE,
        )


def test_build_scenario_unknown_split_wins_over_missing_wind_entry(
    presets: dict[str, AtmosphereSampling],
) -> None:
    with pytest.raises(ValueError, match="unknown split"):
        build_scenario(1, "bogus", presets, CONFIG, wind_config=WIND)


def test_build_scenario_reports_split_missing_from_wind_config(
    presets: dict[str, AtmosphereSampling],
) -> None:
    calm = WindLevel("calm", RelativeRange(), 0.0, RelativeRange())
    with pytest.raises(ValueError, match="no wind levels"):
        build_scenario(
            1, "train", presets, CONFIG, wind_config=WindConfig({"calm": calm}, {"x": ("calm",)})
        )


def test_check_split_coverage() -> None:
    check_split_coverage()
    check_split_coverage(WIND, VEHICLE)
    calm = WindLevel("calm", RelativeRange(), 0.0, RelativeRange())
    with pytest.raises(ValueError, match=r"wind config has no entry for splits \['calm_nominal'"):
        check_split_coverage(WindConfig({"calm": calm}, {"train": ("calm",)}))
    sampling = VehicleSampling(*(RelativeRange(),) * 4)
    with pytest.raises(ValueError, match="vehicle randomization config has no entry"):
        check_split_coverage(None, VehicleRandomizationConfig({"p": sampling}, {"train": "p"}))
    extra = {split: "p" for split in SPLIT_ATMOSPHERE_PRESET} | {"extra": "p"}
    check_split_coverage(None, VehicleRandomizationConfig({"p": sampling}, extra))
