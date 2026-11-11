"""Explicit v2 registration without importing a historical landing environment."""

import gymnasium as gym
from quadcopter_waypoint.landing_v2.contracts import TASK_ID

gym.register(
    id=TASK_ID,
    entry_point=f"{__name__}.env:ShipLandingV2",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:ShipLandingV2Cfg",
        "rl_games_cfg_entry_point": f"{__name__}.agents:rl_games_ppo_cfg.yaml",
    },
)
