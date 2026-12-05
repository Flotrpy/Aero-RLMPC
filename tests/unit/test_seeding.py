import builtins
import random
import sys
import types
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aero_rlmpc.utils import (
    DEFAULT_STREAMS,
    check_disjoint,
    episode_rngs,
    make_rng,
    make_seed_sequence,
    seed_everything,
    seed_range,
    stream_key,
    validate_seed,
)

FAST = settings(max_examples=50, deadline=None)


class TestValidateSeed:
    @pytest.mark.parametrize("seed", [0, 1, 12345, 2**63 - 1])
    def test_accepts_ints(self, seed: int) -> None:
        assert validate_seed(seed) == seed

    @pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
    def test_accepts_numpy_ints(self, dtype: Any) -> None:
        result = validate_seed(dtype(7))
        assert result == 7
        assert type(result) is int

    @pytest.mark.parametrize("seed", [True, False, np.bool_(True)])
    def test_rejects_bool(self, seed: Any) -> None:
        with pytest.raises(TypeError):
            validate_seed(seed)

    @pytest.mark.parametrize("seed", [1.0, None, "1", [1], 1 + 0j])
    def test_rejects_non_integers(self, seed: Any) -> None:
        with pytest.raises(TypeError):
            validate_seed(seed)

    @pytest.mark.parametrize("seed", [-1, 2**63, 2**64])
    def test_rejects_out_of_range(self, seed: int) -> None:
        with pytest.raises(ValueError):
            validate_seed(seed)


class TestStreamKey:
    def test_stable_values(self) -> None:
        assert stream_key("turbulence") == stream_key("turbulence")
        assert stream_key("turbulence") != stream_key("gusts")
        assert stream_key("a") == 0xCA978112

    def test_unicode(self) -> None:
        assert 0 <= stream_key("ß_stream") < 2**32

    @pytest.mark.parametrize("name", ["", None, 3])
    def test_rejects_invalid(self, name: Any) -> None:
        with pytest.raises((TypeError, ValueError)):
            stream_key(name)

    def test_rejects_empty_with_value_error(self) -> None:
        with pytest.raises(ValueError):
            stream_key("")

    def test_rejects_non_string_with_type_error(self) -> None:
        with pytest.raises(TypeError):
            stream_key(3)  # type: ignore[arg-type]


class TestRng:
    def test_seed_sequence_layout(self) -> None:
        sequence = make_seed_sequence(5, "gusts")
        assert sequence.entropy == 5
        assert sequence.spawn_key == (stream_key("gusts"),)

    def test_deterministic(self) -> None:
        first = make_rng(3, "turbulence").standard_normal(16)
        second = make_rng(3, "turbulence").standard_normal(16)
        np.testing.assert_array_equal(first, second)

    def test_streams_differ(self) -> None:
        first = make_rng(3, "turbulence").standard_normal(16)
        second = make_rng(3, "gusts").standard_normal(16)
        assert not np.array_equal(first, second)

    def test_seeds_differ(self) -> None:
        first = make_rng(3, "turbulence").standard_normal(16)
        second = make_rng(4, "turbulence").standard_normal(16)
        assert not np.array_equal(first, second)

    def test_returns_pcg64_generator(self) -> None:
        rng = make_rng(0, "initial_state")
        assert isinstance(rng, np.random.Generator)
        assert isinstance(rng.bit_generator, np.random.PCG64)

    def test_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            make_rng(-1, "gusts")
        with pytest.raises(ValueError):
            make_rng(0, "")


class TestEpisodeRngs:
    def test_default_streams(self) -> None:
        rngs = episode_rngs(11)
        assert tuple(rngs) == DEFAULT_STREAMS

    def test_wind_stream_is_last_and_leaves_earlier_streams_unchanged(self) -> None:
        assert DEFAULT_STREAMS[-1] == "wind"
        legacy = DEFAULT_STREAMS[:-1]
        assert legacy == ("initial_state", "parameters", "turbulence", "gusts", "sensor_noise")
        before = episode_rngs(23, legacy)
        after = episode_rngs(23)
        for name in legacy:
            np.testing.assert_array_equal(before[name].random(8), after[name].random(8))

    def test_matches_make_rng(self) -> None:
        rngs = episode_rngs(11)
        for name in DEFAULT_STREAMS:
            np.testing.assert_array_equal(rngs[name].random(8), make_rng(11, name).random(8))

    def test_adding_streams_leaves_existing_unchanged(self) -> None:
        base = episode_rngs(11)
        extended = episode_rngs(11, (*DEFAULT_STREAMS, "extra"))
        assert "extra" in extended
        for name in DEFAULT_STREAMS:
            np.testing.assert_array_equal(base[name].random(8), extended[name].random(8))

    def test_order_independent(self) -> None:
        forward = episode_rngs(2, ["a", "b"])
        backward = episode_rngs(2, ["b", "a"])
        np.testing.assert_array_equal(forward["a"].random(4), backward["a"].random(4))
        np.testing.assert_array_equal(forward["b"].random(4), backward["b"].random(4))

    def test_streams_are_independent_of_each_other(self) -> None:
        rngs = episode_rngs(1)
        draws = [rngs[name].random(32) for name in DEFAULT_STREAMS]
        for i in range(len(draws)):
            for j in range(i + 1, len(draws)):
                assert not np.array_equal(draws[i], draws[j])

    def test_duplicates_rejected(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            episode_rngs(0, ["a", "b", "a"])

    def test_accepts_generator_of_names(self) -> None:
        assert list(episode_rngs(0, (name for name in ("x", "y")))) == ["x", "y"]


class TestSeedEverything:
    def test_reproduces_python_and_numpy_legacy(self) -> None:
        seed_everything(123)
        python_first = [random.random() for _ in range(4)]
        numpy_first = np.random.random(4)  # noqa: NPY002
        seed_everything(123)
        python_second = [random.random() for _ in range(4)]
        numpy_second = np.random.random(4)  # noqa: NPY002
        assert python_first == python_second
        np.testing.assert_array_equal(numpy_first, numpy_second)

    def test_large_seed_wraps_for_numpy(self) -> None:
        seed_everything(2**40 + 5)
        first = np.random.random(2)  # noqa: NPY002
        seed_everything(2**40 + 5)
        np.testing.assert_array_equal(first, np.random.random(2))  # noqa: NPY002

    def test_invalid_seed(self) -> None:
        with pytest.raises(ValueError):
            seed_everything(-5)

    def test_works_without_torch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_import = builtins.__import__

        def blocked(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "torch" or name.startswith("torch."):
                raise ImportError("torch unavailable")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", blocked)
        seed_everything(9, deterministic_torch=True)

    def test_configures_torch_when_available(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[str, Any]] = []
        fake = types.ModuleType("torch")
        fake.manual_seed = lambda value: calls.append(("seed", value))  # type: ignore[attr-defined]
        fake.use_deterministic_algorithms = lambda flag: calls.append(("det", flag))  # type: ignore[attr-defined]
        fake.set_num_threads = lambda count: calls.append(("threads", count))  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", fake)
        seed_everything(8)
        assert calls == [("seed", 8)]
        calls.clear()
        seed_everything(8, deterministic_torch=True)
        assert calls == [("seed", 8), ("det", True), ("threads", 1)]

    def test_seeds_torch_when_present(self) -> None:
        torch = pytest.importorskip("torch")
        seed_everything(4)
        first = torch.rand(3)
        seed_everything(4)
        assert torch.equal(first, torch.rand(3))


class TestSeedRange:
    def test_basic(self) -> None:
        assert seed_range(10, 5) == range(10, 15)

    @pytest.mark.parametrize("count", [0, -1])
    def test_rejects_non_positive_count(self, count: int) -> None:
        with pytest.raises(ValueError):
            seed_range(0, count)

    def test_rejects_bad_start(self) -> None:
        with pytest.raises(ValueError):
            seed_range(-1, 3)
        with pytest.raises(TypeError):
            seed_range(1.5, 3)  # type: ignore[arg-type]

    @pytest.mark.parametrize("count", [2.0, True, "3"])
    def test_rejects_non_integer_count(self, count: Any) -> None:
        with pytest.raises(TypeError):
            seed_range(0, count)

    def test_last_seed_must_stay_below_two_to_the_63(self) -> None:
        top = 2**63 - 1
        assert seed_range(top, 1) == range(top, top + 1)
        assert seed_range(top - 4, 5)[-1] == top
        with pytest.raises(ValueError, match="seed must satisfy"):
            seed_range(top, 2)
        with pytest.raises(ValueError, match="seed must satisfy"):
            seed_range(0, 2**63 + 1)


class TestCheckDisjoint:
    def test_disjoint_passes(self) -> None:
        check_disjoint({"a": range(0, 10), "b": range(10, 20), "c": range(100, 101)})

    def test_empty_and_single(self) -> None:
        check_disjoint({})
        check_disjoint({"a": range(0, 5)})

    def test_overlap_detected(self) -> None:
        with pytest.raises(ValueError, match=r"'a' and 'c'.*8\.\.9"):
            check_disjoint({"a": range(0, 10), "b": range(20, 30), "c": range(8, 15)})

    def test_containment_detected(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            check_disjoint({"outer": range(0, 100), "inner": range(10, 20)})

    def test_single_shared_seed_detected(self) -> None:
        with pytest.raises(ValueError, match=r"4\.\.4"):
            check_disjoint({"a": range(0, 5), "b": range(4, 9)})


@FAST
@given(seed=st.integers(min_value=0, max_value=2**63 - 1), stream=st.text(min_size=1, max_size=20))
def test_property_same_seed_and_stream_is_deterministic(seed: int, stream: str) -> None:
    first = make_rng(seed, stream).integers(0, 2**32, size=4)
    second = make_rng(seed, stream).integers(0, 2**32, size=4)
    np.testing.assert_array_equal(first, second)


@FAST
@given(name=st.text(min_size=1, max_size=40))
def test_property_stream_key_in_uint32_range(name: str) -> None:
    key = stream_key(name)
    assert 0 <= key < 2**32
    assert key == stream_key(name)


@FAST
@given(
    seed=st.integers(min_value=0, max_value=2**63 - 1),
    names=st.lists(st.text(min_size=1, max_size=8), min_size=1, max_size=5, unique=True),
    extra=st.text(min_size=1, max_size=8),
)
def test_property_adding_stream_preserves_existing(seed: int, names: list[str], extra: str) -> None:
    if extra in names:
        return
    base = episode_rngs(seed, names)
    extended = episode_rngs(seed, [*names, extra])
    for name in names:
        np.testing.assert_array_equal(base[name].random(3), extended[name].random(3))


@FAST
@given(
    start=st.integers(min_value=0, max_value=10_000),
    count=st.integers(min_value=1, max_value=500),
)
def test_property_seed_range_matches_python_range(start: int, count: int) -> None:
    assert seed_range(start, count) == range(start, start + count)
