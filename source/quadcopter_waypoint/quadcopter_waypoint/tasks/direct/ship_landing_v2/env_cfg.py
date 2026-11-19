# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Composition-based v2 task config; scene collision parameters copied from the frozen baseline."""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_assets import CRAZYFLIE_CFG
from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA


@configclass
class ShipLandingV2Cfg(DirectRLEnvCfg):
    """100 Hz CPU physics, 25 Hz actions, intrinsic ten-second task deadline."""

    episode_length_s = 10.0
    is_finite_horizon = True
    decimation = 4
    action_space = 4
    observation_space = OBS_SCHEMA.dim
    state_space = 0
    debug_vis = False
    profile = "approach_static"
    state_source = "sensor_emulated"
    sensor_latency_s = 0.02
    log_mode = "train"
    scenario_seeds = None
    sea_waves: dict | None = None
    sea_config: dict | None = None
    sim: SimulationCfg = SimulationCfg(
        device="cpu",
        dt=0.01,
        render_interval=4,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=16, env_spacing=3.5, replicate_physics=True, clone_in_fabric=False
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    deck_size_x = 0.50
    deck_size_y = 0.50
    pad_thickness = 0.04
    pad_base_height = 0.30

    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    deck: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Deck",
        spawn=sim_utils.CuboidCfg(
            size=(deck_size_x, deck_size_y, pad_thickness),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=2,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.005, rest_offset=0.0
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=20.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.12, 0.42, 0.72), metallic=0.1
            ),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, pad_base_height)),
    )

    ground_slab: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/GroundSlab",
        spawn=sim_utils.CuboidCfg(
            size=(2.0, 2.0, 0.01),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True, disable_gravity=True
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.005, rest_offset=0.0
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.16, 0.18, 0.20)
            ),
            activate_contact_sensors=True,
        ),
        # The top surface is 1 cm above the global plane so this filtered rigid body is the first ground contact.
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.005)),
    )

    deck_contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Deck",
        update_period=0.0,
        history_length=3,
        filter_prim_paths_expr=["/World/envs/env_.*/Robot/body"],
    )

    ground_contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/GroundSlab",
        update_period=0.0,
        history_length=3,
        filter_prim_paths_expr=["/World/envs/env_.*/Robot/body"],
    )
