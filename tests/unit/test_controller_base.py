from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.controllers import OBSERVATION_DIM, Controller, as_observation


class Constant(Controller):
    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)

    def act(self, observation: ArrayLike) -> tuple[NDArray[np.float64], dict[str, Any]]:
        super().act(observation)
        return np.array([0.5, 0.0]), {}


def test_controller_is_abstract() -> None:
    with pytest.raises(TypeError, match="abstract"):
        Controller()  # type: ignore[abstract]


@pytest.mark.parametrize("missing", ["reset", "act"])
def test_subclass_must_implement_both_methods(missing: str) -> None:
    namespace = {name: getattr(Constant, name) for name in ("reset", "act") if name != missing}
    partial = type("Partial", (Controller,), namespace)
    with pytest.raises(TypeError, match=missing):
        partial()


def test_concrete_subclass_follows_interface() -> None:
    controller = Constant()
    assert controller.reset() is None
    assert controller.reset(seed=3) is None
    action, info = controller.act(np.zeros(OBSERVATION_DIM))
    np.testing.assert_array_equal(action, [0.5, 0.0])
    assert info == {}


def test_observation_dimension_is_state_plus_time_to_go() -> None:
    assert OBSERVATION_DIM == 7


def test_as_observation_returns_float_vector() -> None:
    result = as_observation([0, 1, 2, 3, 4, 5, 6])
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, np.arange(7.0))


@pytest.mark.parametrize("shape", [(6,), (8,), (7, 1), (1, 7), ()])
def test_as_observation_rejects_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="shape"):
        as_observation(np.zeros(shape))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_as_observation_rejects_non_finite(bad: float) -> None:
    observation = np.zeros(OBSERVATION_DIM)
    observation[2] = bad
    with pytest.raises(ValueError, match="finite"):
        as_observation(observation)
