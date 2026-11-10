"""Continuous-stage PX4-compatible ship-landing quadcopter task."""

import gymnasium as gym


gym.register(
    id="Isaac-Quadcopter-ShipLanding-Px4ReferenceLoop-Direct-v1",
    entry_point=(
        f"{__name__}.quadrotor_ship_landing_px4_reference_loop_env:"
        "QuadcopterShipLandingPx4ReferenceLoopEnv"
    ),
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.quadrotor_ship_landing_px4_reference_loop_env:"
            "QuadcopterShipLandingPx4ReferenceLoopEnvCfg"
        ),
        "rl_games_cfg_entry_point": f"{__name__}.agents:rl_games_ppo_cfg.yaml",
    },
)
