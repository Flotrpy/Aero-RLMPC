from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aero_rlmpc.atmosphere import (
    AnomalyLayer,
    AtmosphereParams,
    AtmosphereSampling,
    LayerSampling,
    RelativeRange,
    atmosphere_params_from_config,
    atmosphere_sampling_from_config,
    load_atmosphere_presets,
    sample_atmosphere,
)
from aero_rlmpc.utils import ConfigError, make_rng

SEEDS = range(200)

TRAIN = AtmosphereSampling(
    surface_density=RelativeRange(0.0, 0.2),
    scale_height=RelativeRange(0.0, 0.2),
    layers=LayerSampling(count_min=0, count_max=2, amplitude=RelativeRange(0.0, 0.2)),
)
OOD = AtmosphereSampling(
    surface_density=RelativeRange(0.2, 0.4),
    scale_height=RelativeRange(0.2, 0.4),
    layers=LayerSampling(count_min=1, count_max=3, amplitude=RelativeRange(0.2, 0.4)),
)
CALM = AtmosphereSampling(
    surface_density=RelativeRange(),
    scale_height=RelativeRange(),
    layers=LayerSampling(),
)


def draw(sampling: AtmosphereSampling, seed: int) -> AtmosphereParams:
    return sample_atmosphere(make_rng(seed, "parameters"), sampling)


@pytest.mark.parametrize(
    ("low", "high"),
    [(-0.1, 0.2), (0.3, 0.2), (math.nan, 0.2), (0.0, math.inf), (0.0, -math.inf)],
)
def test_relative_range_rejects_invalid(low: float, high: float) -> None:
    with pytest.raises(ValueError):
        RelativeRange(low, high)


def test_relative_range_rejects_non_numbers() -> None:
    with pytest.raises(TypeError):
        RelativeRange(True, 0.2)  # type: ignore[arg-type]


def test_relative_range_contains() -> None:
    annulus = RelativeRange(0.2, 0.4)
    assert annulus.contains(0.2)
    assert annulus.contains(-0.4)
    assert annulus.contains(0.3)
    assert not annulus.contains(0.1)
    assert not annulus.contains(-0.5)
    assert RelativeRange().contains(0.0)


def test_symmetric_range_samples_both_signs_within_bounds() -> None:
    rng = np.random.default_rng(0)
    values = np.array([RelativeRange(0.0, 0.2).sample(rng) for _ in range(2000)])
    assert np.all(np.abs(values) <= 0.2)
    assert (values > 0).sum() > 800
    assert (values < 0).sum() > 800


def test_annular_range_samples_respect_magnitudes() -> None:
    rng = np.random.default_rng(1)
    annulus = RelativeRange(0.2, 0.4)
    values = np.array([annulus.sample(rng) for _ in range(2000)])
    assert np.all((np.abs(values) >= 0.2) & (np.abs(values) <= 0.4))
    assert (values > 0).any()
    assert (values < 0).any()


def test_zero_range_returns_zero_and_advances_stream_like_nonzero() -> None:
    first, second = np.random.default_rng(7), np.random.default_rng(7)
    assert RelativeRange().sample(first) == 0.0
    RelativeRange(0.1, 0.3).sample(second)
    assert first.random() == second.random()


def test_layer_sampling_rejects_invalid() -> None:
    with pytest.raises(TypeError):
        LayerSampling(count_min=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        LayerSampling(count_max=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LayerSampling(count_min=-1)
    with pytest.raises(ValueError):
        LayerSampling(count_min=3, count_max=2)
    with pytest.raises(TypeError):
        LayerSampling(amplitude=0.2)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LayerSampling(center_range=(2.0, 0.2))
    with pytest.raises(ValueError):
        LayerSampling(center_range=(0.2,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LayerSampling(width_range=(0.0, 0.3))
    with pytest.raises(ValueError):
        LayerSampling(width_range=(0.1, math.nan))


def test_layer_sampling_normalizes_ranges() -> None:
    spec = LayerSampling(center_range=[0, 2], width_range=[0.1, 0.3])  # type: ignore[arg-type]
    assert spec.center_range == (0.0, 2.0)
    assert spec.width_range == (0.1, 0.3)


@pytest.mark.parametrize("field", ["surface_density", "scale_height"])
@pytest.mark.parametrize("high", [1.0, 1.5])
def test_sampling_rejects_ranges_reaching_unity(field: str, high: float) -> None:
    kwargs = {
        "surface_density": RelativeRange(),
        "scale_height": RelativeRange(),
        "layers": LayerSampling(),
        field: RelativeRange(0.0, high),
    }
    with pytest.raises(ValueError):
        AtmosphereSampling(**kwargs)


@pytest.mark.parametrize("field", ["surface_density", "scale_height", "layers", "nominal"])
def test_sampling_rejects_wrong_types(field: str) -> None:
    kwargs = {
        "surface_density": RelativeRange(),
        "scale_height": RelativeRange(),
        "layers": LayerSampling(),
        field: "bad",
    }
    with pytest.raises(TypeError):
        AtmosphereSampling(**kwargs)


def test_sample_is_deterministic_per_seed() -> None:
    assert draw(TRAIN, 11) == draw(TRAIN, 11)
    assert draw(TRAIN, 11) != draw(TRAIN, 12)


def test_draw_order_is_documented_by_replay() -> None:
    rng = make_rng(5, "parameters")
    delta_rho = TRAIN.surface_density.sample(rng)
    delta_h = TRAIN.scale_height.sample(rng)
    span = 3
    count = min(int(rng.random() * span), span - 1)
    layers = []
    for _ in range(count):
        amplitude = TRAIN.layers.amplitude.sample(rng)
        center = rng.uniform(0.2, 2.0)
        width = rng.uniform(0.1, 0.3)
        layers.append(AnomalyLayer(amplitude, float(center), float(width)))
    expected = AtmosphereParams(
        surface_density=1.0 * (1.0 + delta_rho),
        scale_height=1.0 * (1.0 + delta_h),
        layers=tuple(layers),
    )
    assert draw(TRAIN, 5) == expected


def test_nominal_is_scaled_and_min_density_preserved() -> None:
    nominal = AtmosphereParams(surface_density=2.0, scale_height=0.5, min_density=0.01)
    sampling = AtmosphereSampling(
        surface_density=RelativeRange(0.0, 0.2),
        scale_height=RelativeRange(0.0, 0.2),
        layers=LayerSampling(),
        nominal=nominal,
    )
    for seed in range(20):
        params = draw(sampling, seed)
        assert 2.0 * 0.8 <= params.surface_density <= 2.0 * 1.2
        assert 0.5 * 0.8 <= params.scale_height <= 0.5 * 1.2
        assert params.min_density == 0.01
        assert params.layers == ()


def test_train_samples_stay_in_range() -> None:
    counts = set()
    for seed in SEEDS:
        params = draw(TRAIN, seed)
        assert abs(params.surface_density - 1.0) <= 0.2
        assert abs(params.scale_height - 1.0) <= 0.2
        counts.add(len(params.layers))
        for layer in params.layers:
            assert abs(layer.amplitude) <= 0.2
            assert 0.2 <= layer.center <= 2.0
            assert 0.1 <= layer.width <= 0.3
    assert counts == {0, 1, 2}


def test_ood_samples_lie_in_annulus() -> None:
    counts = set()
    for seed in SEEDS:
        params = draw(OOD, seed)
        assert 0.2 <= abs(params.surface_density - 1.0) <= 0.4
        assert 0.2 <= abs(params.scale_height - 1.0) <= 0.4
        counts.add(len(params.layers))
        for layer in params.layers:
            assert 0.2 <= abs(layer.amplitude) <= 0.4
    assert counts == {1, 2, 3}


def test_train_and_ood_deviations_share_only_the_boundary() -> None:
    train, ood = TRAIN.surface_density, OOD.surface_density
    assert train.max_magnitude == ood.min_magnitude == 0.2
    for seed in SEEDS:
        delta = draw(OOD, seed).surface_density - 1.0
        assert not train.contains(delta) or math.isclose(abs(delta), 0.2)
    assert train.contains(0.2)
    assert ood.contains(0.2)
    assert not train.contains(0.2 + 1e-9)
    assert not ood.contains(0.2 - 1e-9)


def test_calm_sampling_reproduces_nominal_exactly() -> None:
    for seed in range(10):
        assert draw(CALM, seed) == AtmosphereParams()


PARAMS_CONFIG: dict[str, Any] = {
    "surface_density": 1.0,
    "scale_height": 1.0,
    "min_density": 1.0e-3,
}
SAMPLING_CONFIG: dict[str, Any] = {
    "surface_density": {"min_magnitude": 0.2, "max_magnitude": 0.4},
    "scale_height": {"max_magnitude": 0.2},
    "layers": {
        "count": [1, 3],
        "amplitude": {"min_magnitude": 0.2, "max_magnitude": 0.4},
        "center": [0.2, 2.0],
        "width": [0.1, 0.3],
    },
}


def mutated(base: dict[str, Any], mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    config = copy.deepcopy(base)
    mutate(config)
    return config


def test_params_from_config_with_layers() -> None:
    config = mutated(
        PARAMS_CONFIG,
        lambda c: c.update(layers=[{"amplitude": 0.1, "center": 1.0, "width": 0.2}]),
    )
    params = atmosphere_params_from_config(config)
    assert params == AtmosphereParams(layers=(AnomalyLayer(0.1, 1.0, 0.2),))


def test_params_from_config_without_layers_and_int_values() -> None:
    config = mutated(PARAMS_CONFIG, lambda c: c.update(surface_density=2))
    assert atmosphere_params_from_config(config) == AtmosphereParams(surface_density=2.0)


def test_sampling_from_config_values() -> None:
    nominal = AtmosphereParams(surface_density=2.0)
    sampling = atmosphere_sampling_from_config(SAMPLING_CONFIG, nominal)
    assert sampling.nominal is nominal
    assert sampling.surface_density == RelativeRange(0.2, 0.4)
    assert sampling.scale_height == RelativeRange(0.0, 0.2)
    assert sampling.layers == LayerSampling(1, 3, RelativeRange(0.2, 0.4), (0.2, 2.0), (0.1, 0.3))


def _del(*path: str) -> Callable[[dict[str, Any]], None]:
    def mutate(config: dict[str, Any]) -> None:
        node = config
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]

    return mutate


def _set(*path_and_value: Any) -> Callable[[dict[str, Any]], None]:
    *path, value = path_and_value

    def mutate(config: dict[str, Any]) -> None:
        node = config
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return mutate


BAD_PARAMS = [
    pytest.param(_del("scale_height"), id="missing-key"),
    pytest.param(_set("extra", 1), id="unknown-key"),
    pytest.param(_set("surface_density", True), id="bool-number"),
    pytest.param(_set("surface_density", "1.0"), id="string-number"),
    pytest.param(_set("surface_density", -1.0), id="non-positive"),
    pytest.param(_set("scale_height", float("nan")), id="nan"),
    pytest.param(_set("layers", {"amplitude": 0.1}), id="layers-not-list"),
    pytest.param(_set("layers", [1.0]), id="layer-not-mapping"),
    pytest.param(_set("layers", [{"amplitude": 0.1, "center": 1.0}]), id="layer-missing-key"),
    pytest.param(
        _set("layers", [{"amplitude": 0.1, "center": 1.0, "width": 0.0}]), id="layer-zero-width"
    ),
]


@pytest.mark.parametrize("mutate", BAD_PARAMS)
def test_params_from_config_rejects_malformed(mutate: Callable[[dict[str, Any]], None]) -> None:
    with pytest.raises(ConfigError, match="broken"):
        atmosphere_params_from_config(mutated(PARAMS_CONFIG, mutate), "broken")


def test_params_from_config_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError):
        atmosphere_params_from_config([1.0])  # type: ignore[arg-type]


BAD_SAMPLING = [
    pytest.param(_del("surface_density"), id="missing-top-key"),
    pytest.param(_set("unknown", 1), id="unknown-top-key"),
    pytest.param(_set("surface_density", 0.2), id="range-not-mapping"),
    pytest.param(_del("surface_density", "max_magnitude"), id="missing-max-magnitude"),
    pytest.param(_set("surface_density", "extra", 1), id="unknown-range-key"),
    pytest.param(_set("surface_density", "max_magnitude", True), id="bool-magnitude"),
    pytest.param(_set("surface_density", "max_magnitude", "0.4"), id="string-magnitude"),
    pytest.param(_set("surface_density", "min_magnitude", 0.5), id="min-above-max"),
    pytest.param(_set("scale_height", "max_magnitude", 1.0), id="max-magnitude-unity"),
    pytest.param(_set("layers", [1, 3]), id="layers-not-mapping"),
    pytest.param(_del("layers", "width"), id="missing-layer-key"),
    pytest.param(_set("layers", "count", [1]), id="count-wrong-length"),
    pytest.param(_set("layers", "count", 3), id="count-not-list"),
    pytest.param(_set("layers", "count", [1.0, 3]), id="count-float"),
    pytest.param(_set("layers", "count", [True, 3]), id="count-bool"),
    pytest.param(_set("layers", "count", [3, 1]), id="count-reversed"),
    pytest.param(_set("layers", "center", [2.0, 0.2]), id="center-reversed"),
    pytest.param(_set("layers", "center", ["a", 1.0]), id="center-string"),
    pytest.param(_set("layers", "width", [0.0, 0.3]), id="width-zero"),
]


@pytest.mark.parametrize("mutate", BAD_SAMPLING)
def test_sampling_from_config_rejects_malformed(mutate: Callable[[dict[str, Any]], None]) -> None:
    with pytest.raises(ConfigError, match="broken"):
        atmosphere_sampling_from_config(
            mutated(SAMPLING_CONFIG, mutate), AtmosphereParams(), "broken"
        )


def test_sampling_from_config_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError):
        atmosphere_sampling_from_config("bad", AtmosphereParams())  # type: ignore[arg-type]


def test_load_presets_from_yaml(tmp_yaml: Callable[..., Path]) -> None:
    path = tmp_yaml(
        """
        atmosphere:
          nominal: {surface_density: 2.0, scale_height: 0.5, min_density: 0.01}
          presets:
            calm:
              surface_density: {max_magnitude: 0}
              scale_height: {max_magnitude: 0}
              layers:
                count: [0, 0]
                amplitude: {max_magnitude: 0}
                center: [0.2, 2.0]
                width: [0.1, 0.3]
        """
    )
    nominal, presets = load_atmosphere_presets(path)
    assert nominal == AtmosphereParams(surface_density=2.0, scale_height=0.5, min_density=0.01)
    assert list(presets) == ["calm"]
    assert presets["calm"].nominal == nominal


NOMINAL_YAML = "{surface_density: 1.0, scale_height: 1.0, min_density: 0.001}"


@pytest.mark.parametrize(
    "text",
    [
        "other: 1",
        "atmosphere: 3",
        f"atmosphere: {{nominal: {NOMINAL_YAML}}}",
        "atmosphere: {nominal: 1, presets: {a: {}}}",
        f"atmosphere: {{nominal: {NOMINAL_YAML}, presets: {{}}}}",
        f"atmosphere: {{nominal: {NOMINAL_YAML}, presets: {{a: 1}}}}",
        f"atmosphere: {{nominal: {NOMINAL_YAML}, presets: {{a: {{}}}}}}",
        "atmosphere: {nominal: {surface_density: -1.0, scale_height: 1.0, min_density: 0.001},"
        " presets: {a: {}}}",
    ],
)
def test_load_presets_rejects_malformed(tmp_yaml: Callable[..., Path], text: str) -> None:
    with pytest.raises(ConfigError):
        load_atmosphere_presets(tmp_yaml(text))


@pytest.fixture(scope="module")
def real_presets() -> tuple[AtmosphereParams, dict[str, AtmosphereSampling]]:
    root = Path(__file__).resolve().parent.parent.parent
    return load_atmosphere_presets(root / "configs" / "env" / "atmosphere.yaml")


def test_real_presets_match_specification(
    real_presets: tuple[AtmosphereParams, dict[str, AtmosphereSampling]],
) -> None:
    nominal, presets = real_presets
    assert nominal == AtmosphereParams(1.0, 1.0, (), 1e-3)
    assert list(presets) == ["nominal", "train", "ood_atmos", "ood_combined"]
    assert presets["nominal"] == CALM
    assert presets["train"] == TRAIN
    assert presets["ood_atmos"] == OOD
    assert presets["ood_combined"] == OOD


def test_real_nominal_preset_is_calm(
    real_presets: tuple[AtmosphereParams, dict[str, AtmosphereSampling]],
) -> None:
    nominal, presets = real_presets
    for seed in range(10):
        assert draw(presets["nominal"], seed) == nominal
