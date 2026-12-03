from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from viz_data import build_summary


@pytest.fixture(scope="session")
def summary_dir(
    tiny_experiment_configs: Path,
    experiment_mapping: Callable[..., dict[str, Any]],
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    base = tmp_path_factory.mktemp("viz_summary")
    return build_summary(
        base / "summaries" / "tiny", base / "raw", tiny_experiment_configs, experiment_mapping
    )


@pytest.fixture(scope="session")
def summary_tables(summary_dir: Path) -> dict[str, pd.DataFrame]:
    return {path.stem: pd.read_csv(path, encoding="utf-8") for path in summary_dir.glob("*.csv")}
