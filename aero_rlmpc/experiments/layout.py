from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

RUNS_DIR = "runs"
EVALUATION_DIR = "evaluation"
CONFIGS_DIR = "configs"
EXPERIMENT_MANIFEST = "experiment_manifest.json"
EVALUATION_META_SUFFIX = ".meta.json"
JOB_COMPLETED = "completed"
JOB_SKIPPED = "skipped"
JOB_FAILED = "failed"
JOB_MISSING = "missing_run"
RUN_NAME = re.compile(r"(ppo|hybrid)_seed(\d+)")


def run_dir_for(root: Path, condition: str, controller: str, seed: int) -> Path:
    return root / RUNS_DIR / condition / f"{controller}_seed{seed}"


def evaluation_dir_for(root: Path, condition: str) -> Path:
    return root / EVALUATION_DIR / condition


def evaluation_stem(controller: str, training_seed: int | None) -> str:
    return controller if training_seed is None else f"{controller}_seed{training_seed}"


def episodes_path(output_dir: Path, controller: str, training_seed: int | None, split: str) -> Path:
    return output_dir / f"{evaluation_stem(controller, training_seed)}_{split}.csv"


def meta_path(csv_path: Path) -> Path:
    return csv_path.with_suffix(EVALUATION_META_SUFFIX)


def write_json(path: Path, document: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with open(handle, "w", encoding="utf-8", newline="") as stream:
            json.dump(document, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return path
