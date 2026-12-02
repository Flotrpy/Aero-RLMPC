from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aero_rlmpc.atmosphere import (
    RelativeRange,
    WindConfig,
    WindLevel,
    WindModel,
    build_wind_model,
    load_wind_config,
    sample_wind_level,
    sample_wind_model,
    wind_config_from_config,
)
from aero_rlmpc.utils import ConfigError, episode_rngs

FAST = settings(max_examples=30, deadline=None)
SEEDS = range(300)

CALM = WindLevel("calm", RelativeRange(), 0.0, RelativeRange())
LIGHT = WindLevel("light", RelativeRange(0.0, 0.1), 0.02, RelativeRange())
MODERATE = WindLevel("moderate", RelativeRange(0.0, 0.2), 0.05, RelativeRange(0.0, 0.15))
SEVERE = WindLevel("severe", RelativeRange(0.2, 0.35), 0.10, RelativeRange(0.15, 0.30))

CONFIG: dict[str, Any] = {
    "common": {
        "exponent": [0.1, 0.3],
        "time_constant": 1.0,
        "vertical_ratio": 0.5,
        "reference_altitude": 1.0,
        "min_altitude": 0.05,
        "gust_half_duration": [0.5, 1.5],
        "gust_onset": [1.0, 12.0],
    },
    "levels": {
        "calm": {
            "mean_speed": {"max_magnitude": 0.0},
            "sigma": 0.0,
            "gust_amplitude": {"max_magnitude": 0.0},
        },
        "severe": {
            "mean_speed": {"min_magnitude": 0.2, "max_magnitude": 0.35},
            "sigma": 0.1,
            "gust_amplitude": {"min_magnitude": 0.15, "max_magnitude": 0.3},
        },
    },
    "splits": {"train": ["calm", "severe"], "test": ["severe"]},
}


def streams(seed: int) -> tuple[np.random.Generator, np.random.Generator, np.random.Generator]:
    rngs = episode_rngs(seed)
    return rngs["wind"], rngs["gusts"], rngs["turbulence"]


def sample(choices: list[WindLevel], seed: int) -> WindModel:
    return sample_wind_model(choices, *streams(seed))


def test_level_defaults() -> None:
    assert (CALM.exponent_range, CALM.time_constant, CALM.vertical_ratio) == ((0.1, 0.3), 1.0, 0.5)
    assert (CALM.reference_altitude, CALM.min_altitude) == (1.0, 0.05)
    assert CALM.gust_half_duration_range == (0.5, 1.5)
    assert CALM.gust_onset_range == (1.0, 12.0)


def test_level_normalizes_ranges_and_is_frozen() -> None:
    level = WindLevel("x", RelativeRange(), 1, RelativeRange(), exponent_range=[0, 1])  # type: ignore[arg-type]
    assert level.exponent_range == (0.0, 1.0)
    assert type(level.sigma) is float
    with pytest.raises(dataclasses.FrozenInstanceError):
        level.sigma = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "changes",
    [
        {"name": ""},
        {"sigma": -0.1},
        {"sigma": float("nan")},
        {"time_constant": 0.0},
        {"vertical_ratio": -1.0},
        {"reference_altitude": 0.0},
        {"min_altitude": -0.05},
        {"exponent_range": (-0.1, 0.3)},
        {"exponent_range": (0.3, 0.1)},
        {"exponent_range": (0.1,)},
        {"gust_half_duration_range": (0.0, 1.0)},
        {"gust_onset_range": (-1.0, 2.0)},
        {"gust_onset_range": (3.0, 2.0)},
    ],
)
def test_level_rejects_invalid_values(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(CALM, **changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"name": 3},
        {"mean_speed": (0.0, 0.1)},
        {"gust_amplitude": 0.1},
        {"sigma": "0.1"},
        {"time_constant": None},
    ],
)
def test_level_rejects_wrong_types(changes: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        dataclasses.replace(CALM, **changes)


def test_wind_config_choices_and_immutability() -> None:
    config = WindConfig({"calm": CALM, "severe": SEVERE}, {"a": ["severe", "calm"], "b": ("calm",)})
    assert config.choices("a") == (SEVERE, CALM)
    assert config.choices("b") == (CALM,)
    with pytest.raises(TypeError):
        config.levels["x"] = CALM  # type: ignore[index]
    with pytest.raises(TypeError):
        config.splits["x"] = ("calm",)  # type: ignore[index]
    with pytest.raises(ValueError, match="no wind levels"):
        config.choices("zzz")


@pytest.mark.parametrize(
    "levels, splits",
    [
        ({}, {"a": ("calm",)}),
        ({"calm": CALM}, {}),
        ({"calm": CALM}, {"a": ()}),
        ({"calm": CALM}, {"a": ("calm", "calm")}),
        ({"calm": CALM}, {"a": ("missing",)}),
        ({"other": CALM}, {"a": ("other",)}),
    ],
)
def test_wind_config_rejects_inconsistent_values(
    levels: dict[str, WindLevel], splits: dict[str, tuple[str, ...]]
) -> None:
    with pytest.raises(ValueError):
        WindConfig(levels, splits)


def test_wind_config_rejects_non_levels() -> None:
    with pytest.raises(TypeError):
        WindConfig({"calm": "calm"}, {"a": ("calm",)})  # type: ignore[dict-item]


def test_level_choice_is_roughly_uniform() -> None:
    choices = [CALM, LIGHT, MODERATE, SEVERE]
    rng = episode_rngs(1)["wind"]
    counts = {level.name: 0 for level in choices}
    for _ in range(4000):
        counts[sample_wind_level(rng, choices).name] += 1
    assert all(850 <= count <= 1150 for count in counts.values())


def test_level_choice_is_uniform_over_the_given_choices_only() -> None:
    rng = episode_rngs(2)["wind"]
    names = {sample_wind_level(rng, [LIGHT, MODERATE]).name for _ in range(200)}
    assert names == {"light", "moderate"}


def test_level_choice_always_consumes_one_draw() -> None:
    for choices in ([SEVERE], [LIGHT, MODERATE], [CALM, LIGHT, MODERATE, SEVERE]):
        used, reference = episode_rngs(3)["wind"], episode_rngs(3)["wind"]
        sample_wind_level(used, choices)
        reference.random()
        assert used.random() == reference.random()


def test_level_choice_handles_upper_edge() -> None:
    class Edge(np.random.Generator):
        def random(self, *args: Any, **kwargs: Any) -> Any:
            return 1.0

    assert sample_wind_level(Edge(np.random.PCG64(0)), [LIGHT, MODERATE]) is MODERATE


def test_level_choice_validation() -> None:
    rng = episode_rngs(0)["wind"]
    with pytest.raises(ValueError, match="non-empty"):
        sample_wind_level(rng, [])
    with pytest.raises(TypeError, match="WindLevel"):
        sample_wind_level(rng, ["calm"])  # type: ignore[list-item]


def test_draw_order_is_documented_and_fixed() -> None:
    level = dataclasses.replace(SEVERE, exponent_range=(0.1, 0.3))
    model = sample([level], 17)
    wind, gust, turbulence = streams(17)
    wind.random()
    mean_speed = wind.uniform(0.2, 0.35) * (1.0 if wind.random() < 0.5 else -1.0)
    exponent = wind.uniform(0.1, 0.3)
    amplitude = gust.uniform(0.15, 0.30) * (1.0 if gust.random() < 0.5 else -1.0)
    onset = gust.uniform(1.0, 12.0)
    half_duration = gust.uniform(0.5, 1.5)
    initial = np.array([0.10, 0.05]) * turbulence.standard_normal(2)
    assert model.shear.mean_speed == mean_speed
    assert model.shear.exponent == exponent
    assert (model.gust.amplitude, model.gust.onset, model.gust.half_duration) == (
        amplitude,
        onset,
        half_duration,
    )
    assert np.array_equal(model.turbulence.value, initial)


def test_stream_positions_do_not_depend_on_level() -> None:
    positions = set()
    for level in (CALM, LIGHT, MODERATE, SEVERE):
        wind, gust, turbulence = streams(5)
        sample_wind_model([level], wind, gust, turbulence)
        positions.add((wind.random(), gust.random(), turbulence.random()))
    assert len(positions) == 1
    wind, gust, turbulence = streams(5)
    wind.random(4)
    gust.random(4)
    turbulence.standard_normal(2)
    assert positions == {(wind.random(), gust.random(), turbulence.random())}


def test_stream_positions_do_not_depend_on_number_of_choices() -> None:
    positions = set()
    for choices in ([SEVERE], [LIGHT, SEVERE], [CALM, LIGHT, MODERATE, SEVERE]):
        wind, gust, turbulence = streams(6)
        sample_wind_model(choices, wind, gust, turbulence)
        positions.add((wind.random(), gust.random(), turbulence.random()))
    assert len(positions) == 1


def test_sampling_is_deterministic() -> None:
    first, second = sample([LIGHT, MODERATE], 9), sample([LIGHT, MODERATE], 9)
    assert first.shear == second.shear
    assert first.gust == second.gust
    for _ in range(10):
        assert np.array_equal(first(1.0), second(1.0))
        first.advance(0.05)
        second.advance(0.05)
    assert sample([LIGHT, MODERATE], 9).shear != sample([LIGHT, MODERATE], 10).shear


def test_build_wind_model_uses_given_level() -> None:
    wind, gust, turbulence = streams(4)
    model = build_wind_model(SEVERE, wind, gust, turbulence)
    assert 0.2 <= abs(model.shear.mean_speed) <= 0.35
    assert model.turbulence.sigma == 0.10
    assert model.turbulence.time_constant == 1.0
    assert (model.shear.reference_altitude, model.shear.min_altitude) == (1.0, 0.05)


def test_level_parameters_propagate_to_components() -> None:
    level = dataclasses.replace(
        SEVERE,
        time_constant=2.5,
        vertical_ratio=0.25,
        reference_altitude=2.0,
        min_altitude=0.1,
    )
    model = sample([level], 1)
    assert model.turbulence.time_constant == 2.5
    assert model.turbulence.vertical_ratio == 0.25
    assert (model.shear.reference_altitude, model.shear.min_altitude) == (2.0, 0.1)


def test_severe_samples_stay_in_held_out_ranges_with_both_signs() -> None:
    speeds, amplitudes = [], []
    for seed in SEEDS:
        model = sample([SEVERE], seed)
        assert 0.2 <= abs(model.shear.mean_speed) <= 0.35
        assert 0.15 <= abs(model.gust.amplitude) <= 0.30
        assert 0.1 <= model.shear.exponent <= 0.3
        assert 1.0 <= model.gust.onset <= 12.0
        assert 0.5 <= model.gust.half_duration <= 1.5
        speeds.append(model.shear.mean_speed)
        amplitudes.append(model.gust.amplitude)
    assert min(speeds) < 0.0 < max(speeds)
    assert min(amplitudes) < 0.0 < max(amplitudes)


def test_moderate_and_light_ranges() -> None:
    for seed in SEEDS:
        moderate = sample([MODERATE], seed)
        assert abs(moderate.shear.mean_speed) <= 0.2
        assert abs(moderate.gust.amplitude) <= 0.15
        light = sample([LIGHT], seed)
        assert abs(light.shear.mean_speed) <= 0.1
        assert light.gust.amplitude == 0.0


def test_light_has_no_gust_at_any_time() -> None:
    gust = sample([LIGHT], 3).gust
    assert gust.amplitude == 0.0
    assert all(gust(0.05 * step) == 0.0 for step in range(300))


def test_calm_is_exactly_zero_wind_everywhere() -> None:
    for seed in range(20):
        model = sample([CALM], seed)
        for _ in range(100):
            for altitude in (0.0, 0.5, 2.5):
                assert model(altitude).tolist() == [0.0, 0.0]
            model.advance(0.05)


def test_mixed_choices_hit_every_level() -> None:
    seen = set()
    for seed in SEEDS:
        model = sample([LIGHT, SEVERE], seed)
        seen.add(model.turbulence.sigma)
    assert seen == {0.02, 0.10}


@FAST
@given(st.integers(0, 2**63 - 1))
def test_any_seed_gives_valid_finite_wind(seed: int) -> None:
    model = sample([CALM, LIGHT, MODERATE, SEVERE], seed)
    for _ in range(5):
        assert np.all(np.isfinite(model(1.0)))
        model.advance(0.05)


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


def test_from_config_builds_levels_and_splits() -> None:
    config = wind_config_from_config(CONFIG)
    assert set(config.levels) == {"calm", "severe"}
    severe = config.levels["severe"]
    assert severe == dataclasses.replace(SEVERE, sigma=0.1, gust_amplitude=SEVERE.gust_amplitude)
    assert config.choices("train") == (config.levels["calm"], severe)
    assert config.choices("test") == (severe,)


BAD_CONFIGS = [
    pytest.param(_delete("common"), id="missing-common"),
    pytest.param(_delete("levels"), id="missing-levels"),
    pytest.param(_delete("splits"), id="missing-splits"),
    pytest.param(_assign("extra", 1), id="unknown-section"),
    pytest.param(_assign("common", [1]), id="common-not-mapping"),
    pytest.param(_delete("common", "exponent"), id="missing-common-key"),
    pytest.param(_assign("common", "extra", 1.0), id="unknown-common-key"),
    pytest.param(_assign("common", "exponent", [0.1]), id="exponent-short"),
    pytest.param(_assign("common", "exponent", 0.1), id="exponent-scalar"),
    pytest.param(_assign("common", "exponent", [-0.1, 0.3]), id="exponent-negative"),
    pytest.param(_assign("common", "time_constant", 0.0), id="zero-time-constant"),
    pytest.param(_assign("common", "time_constant", "1"), id="string-time-constant"),
    pytest.param(_assign("common", "vertical_ratio", True), id="bool-ratio"),
    pytest.param(_assign("common", "gust_onset", [5.0, 1.0]), id="onset-reversed"),
    pytest.param(_assign("common", "gust_half_duration", [0.0, 1.0]), id="zero-half-duration"),
    pytest.param(_assign("levels", {}), id="no-levels"),
    pytest.param(_assign("levels", [1]), id="levels-not-mapping"),
    pytest.param(_assign("levels", "calm", 3), id="level-not-mapping"),
    pytest.param(_delete("levels", "calm", "sigma"), id="missing-level-key"),
    pytest.param(_assign("levels", "calm", "extra", 1.0), id="unknown-level-key"),
    pytest.param(_assign("levels", "calm", "sigma", -0.1), id="negative-sigma"),
    pytest.param(_assign("levels", "calm", "mean_speed", {}), id="range-missing-max"),
    pytest.param(_assign("levels", "calm", "mean_speed", 0.1), id="range-scalar"),
    pytest.param(
        _assign("levels", "calm", "gust_amplitude", {"min_magnitude": 1.0, "max_magnitude": 0.5}),
        id="range-reversed",
    ),
    pytest.param(_assign("splits", {}), id="no-splits"),
    pytest.param(_assign("splits", [1]), id="splits-not-mapping"),
    pytest.param(_assign("splits", "train", "calm"), id="split-not-list"),
    pytest.param(_assign("splits", "train", [1]), id="split-entry-not-string"),
    pytest.param(_assign("splits", "train", []), id="split-empty"),
    pytest.param(_assign("splits", "train", ["calm", "calm"]), id="split-duplicate"),
    pytest.param(_assign("splits", "train", ["gale"]), id="split-unknown-level"),
]


@pytest.mark.parametrize("mutate", BAD_CONFIGS)
def test_from_config_rejects_malformed(mutate: Callable[[dict[str, Any]], None]) -> None:
    with pytest.raises(ConfigError, match="broken"):
        wind_config_from_config(mutated(mutate), "broken")


def test_from_config_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError, match="wind"):
        wind_config_from_config([1.0])  # type: ignore[arg-type]


def test_repository_yaml_matches_specification_table(repo_root: Path) -> None:
    path = repo_root / "configs" / "env" / "wind.yaml"
    assert path.read_text(encoding="utf-8").splitlines()[0] == (
        "# Provisional normalized values; not validated physical data. "
        "See docs/SPECIFICATION.md §5.2."
    )
    config = load_wind_config(path)
    assert list(config.levels) == ["calm", "light", "moderate", "severe"]
    assert config.levels["calm"] == CALM
    assert config.levels["light"] == LIGHT
    assert config.levels["moderate"] == MODERATE
    assert config.levels["severe"] == SEVERE
    assert {
        split: tuple(level.name for level in config.choices(split)) for split in config.splits
    } == {
        "train": ("light", "moderate"),
        "validation": ("light", "moderate"),
        "id_test": ("light", "moderate"),
        "ood_wind": ("severe",),
        "ood_atmos": ("moderate",),
        "ood_combined": ("severe",),
        "calm_nominal": ("calm",),
    }


def test_load_from_yaml_text(tmp_yaml: Callable[..., Path], repo_root: Path) -> None:
    text = (
        (repo_root / "configs" / "env" / "wind.yaml")
        .read_text(encoding="utf-8")
        .replace("0.35", "0.4")
    )
    assert load_wind_config(tmp_yaml(text)).levels["severe"].mean_speed.max_magnitude == 0.4


@pytest.mark.parametrize("text", ["foo: 1", "wind: 3", "wind: {}", ""])
def test_load_rejects_malformed(tmp_yaml: Callable[..., Path], text: str) -> None:
    with pytest.raises(ConfigError):
        load_wind_config(tmp_yaml(text))


def test_load_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_wind_config(tmp_path / "absent.yaml")
