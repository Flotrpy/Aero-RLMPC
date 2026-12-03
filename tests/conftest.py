from __future__ import annotations

import shutil
import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from aero_rlmpc.controllers.residual import ResidualConfig
from aero_rlmpc.training.config import PPOTrainingConfig
from aero_rlmpc.training.hybrid_config import HybridTrainingConfig


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def tmp_yaml(tmp_path: Path) -> Callable[..., Path]:
    def write(text: str, name: str = "config.yaml") -> Path:
        path = tmp_path / name
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    return write


@pytest.fixture
def tiny_config() -> PPOTrainingConfig:
    return PPOTrainingConfig(
        n_steps=32,
        batch_size=16,
        n_epochs=1,
        net_arch_pi=(8,),
        net_arch_vf=(8,),
        total_timesteps=64,
        checkpoint_freq=32,
        eval_freq=32,
        eval_episodes=1,
        train_split="calm_nominal",
        validation_split="calm_nominal",
    )


@pytest.fixture
def tiny_hybrid_config(tiny_config: PPOTrainingConfig) -> HybridTrainingConfig:
    return HybridTrainingConfig(tiny_config, ResidualConfig())


@pytest.fixture(scope="session")
def fast_configs(repo_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    configs = tmp_path_factory.mktemp("fast_configs") / "configs"
    shutil.copytree(repo_root / "configs", configs)
    path = configs / "controllers" / "mpc.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["mpc"]["horizon"] = 5
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    path = configs / "env" / "default.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["env"]["timing"]["t_max"] = 2.0
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return configs
