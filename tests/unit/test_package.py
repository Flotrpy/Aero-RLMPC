import tomllib
from pathlib import Path
from types import ModuleType

import pytest

import aero_rlmpc
import aero_rlmpc.atmosphere
import aero_rlmpc.controllers
import aero_rlmpc.dynamics
import aero_rlmpc.envs
import aero_rlmpc.evaluation
import aero_rlmpc.training
import aero_rlmpc.utils
import aero_rlmpc.visualization


def test_version_matches_pyproject(repo_root: Path) -> None:
    with open(repo_root / "pyproject.toml", "rb") as handle:
        project = tomllib.load(handle)["project"]
    assert aero_rlmpc.__version__ == project["version"]


def test_public_api() -> None:
    assert aero_rlmpc.__all__ == ["__version__"]


@pytest.mark.parametrize(
    "module",
    [
        aero_rlmpc.utils,
        aero_rlmpc.atmosphere,
        aero_rlmpc.dynamics,
        aero_rlmpc.envs,
        aero_rlmpc.controllers,
        aero_rlmpc.evaluation,
        aero_rlmpc.training,
        aero_rlmpc.visualization,
    ],
)
def test_subpackage_exports_exist(module: ModuleType) -> None:
    for name in module.__all__:
        assert hasattr(module, name)
