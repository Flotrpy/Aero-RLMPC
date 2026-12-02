import tomllib
from pathlib import Path

import aero_rlmpc
import aero_rlmpc.utils


def test_version_matches_pyproject(repo_root: Path) -> None:
    with open(repo_root / "pyproject.toml", "rb") as handle:
        project = tomllib.load(handle)["project"]
    assert aero_rlmpc.__version__ == project["version"]


def test_public_api() -> None:
    assert aero_rlmpc.__all__ == ["__version__"]
    for name in aero_rlmpc.utils.__all__:
        assert hasattr(aero_rlmpc.utils, name)
