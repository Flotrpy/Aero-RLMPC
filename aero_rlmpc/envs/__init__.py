import gymnasium

from aero_rlmpc.envs.config import (
    ActuatorConfig,
    EnvConfig,
    InitialStateBox,
    LandingConfig,
    LimitsConfig,
    ReferenceProfile,
    RewardConfig,
    SensorConfig,
    TimingConfig,
    env_config_from_config,
    load_env_config,
)
from aero_rlmpc.envs.descent_env import (
    DescentEnv,
    WindFactory,
    default_config_dir,
    make_env,
)
from aero_rlmpc.envs.overrides import (
    ConfigOverrides,
    overlay_config_dir,
    overrides_from_config,
)
from aero_rlmpc.envs.scenarios import (
    SPLIT_ATMOSPHERE_PRESET,
    Scenario,
    VehicleSampler,
    build_scenario,
    check_split_coverage,
    resolve_atmosphere_preset,
    sample_initial_state,
    split_episode_seeds,
)
from aero_rlmpc.envs.sensors import SensorModel
from aero_rlmpc.envs.wrappers import (
    ACTION_BOX_HIGH,
    ACTION_BOX_LOW,
    ActionRescaleWrapper,
    ResidualActionWrapper,
    rescale_action,
)

ENV_ID = "AeroRLMPC/Descent-v0"


def register_envs() -> None:
    if ENV_ID not in gymnasium.registry:
        gymnasium.register(id=ENV_ID, entry_point="aero_rlmpc.envs.descent_env:make_env")


register_envs()

__all__ = [
    "ACTION_BOX_HIGH",
    "ACTION_BOX_LOW",
    "ENV_ID",
    "SPLIT_ATMOSPHERE_PRESET",
    "ActionRescaleWrapper",
    "ActuatorConfig",
    "ConfigOverrides",
    "DescentEnv",
    "EnvConfig",
    "InitialStateBox",
    "LandingConfig",
    "LimitsConfig",
    "ReferenceProfile",
    "ResidualActionWrapper",
    "RewardConfig",
    "Scenario",
    "SensorConfig",
    "SensorModel",
    "TimingConfig",
    "VehicleSampler",
    "WindFactory",
    "build_scenario",
    "check_split_coverage",
    "default_config_dir",
    "env_config_from_config",
    "load_env_config",
    "make_env",
    "overlay_config_dir",
    "overrides_from_config",
    "register_envs",
    "rescale_action",
    "resolve_atmosphere_preset",
    "sample_initial_state",
    "split_episode_seeds",
]
