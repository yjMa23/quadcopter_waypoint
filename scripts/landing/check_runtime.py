"""Actual DirectRLEnv reset/step acceptance, using public reset and step for all simulation."""

import json
import traceback
from _runtime import launch_worker, bootstrap

launch_worker("runtime")


def options(parser):
    """Allow the focused public authority boundary check without repeating the full reset matrix."""
    parser.add_argument("--authority-only", action="store_true")
    parser.add_argument("--reset-only", action="store_true")
    parser.add_argument("--describe-model", action="store_true")
    parser.add_argument("--state-boundary-only", action="store_true")


args, app, env = bootstrap(options)


def check_public_authority():
    """Verify last-substep takeover is immediately visible to actor and BC masks through public observations."""
    import torch
    from quadcopter_waypoint.landing_v2.baselines import baseline_action
    from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA

    task = env.unwrapped
    task.set_profile("approach_static", list(range(2000, 2000 + args.num_envs)))
    task.cfg.log_mode = "eval"
    obs, _ = env.reset(seed=2000)
    last_takeovers = 0
    for _ in range(250):
        obs, reward, term, trunc, info = env.step(baseline_action(obs["policy"]))
        flight = obs["policy"][:, OBS_SCHEMA.slices["supervisor"]][:, :2].sum(-1) > 0.5
        torch.testing.assert_close(
            flight, task.get_debug_state()["authority"], atol=0, rtol=0
        )
        before = torch.tensor(info["physics"][-2]["authority"])
        after = torch.tensor(info["physics"][-1]["authority"])
        last_takeovers += int((before & ~after).sum())
    if args.num_envs == 16:
        assert last_takeovers > 0
    return dict(
        run_completed=True,
        authority_observation="PASS",
        BC_flight_mask="PASS",
        last_substep_takeovers=last_takeovers,
    )


def check_state_boundary():
    """Probe actual sensor production against altered truth/future channels without a physics step."""
    import torch
    from quadcopter_waypoint.landing_v2.observation import (
        ObservationProvider,
        ObservationEncoder,
        ControlMemory,
    )
    from quadcopter_waypoint.landing_v2.supervisor import Supervisor
    from quadcopter_waypoint.landing_v2.evaluator import LandingEvaluator
    from quadcopter_waypoint.landing_v2.backends.isaac import read_truth
    from quadcopter_waypoint.landing_v2.baselines import baseline_action

    task = env.unwrapped
    env.reset(seed=args.seed)
    time_before = task.sim.current_time
    matrix = task.deck_sensor.data.force_matrix_w
    original_force = matrix.clone()
    original_amplitude = task.trajectory.amplitude.clone()
    original_native = task.get_debug_state()
    packets = []
    observations = []
    actions = []
    authorities = []
    failures = []
    try:
        for force, amplitude in ((0.0, 0.0), (1e6, 0.5)):
            # Only diagnostic cached truth and unexecuted future parameters change. Never submit a
            # target/wrench, rewrite robot state, step physics, or use this probe as a policy result.
            matrix.fill_(force)
            task.trajectory.amplitude.fill_(amplitude)
            truth = read_truth(
                task.robot,
                task.driver,
                task.deck_sensor,
                task.ground_sensor,
                task.vehicle,
                task.terrain.env_origins,
                task.eval_cfg,
                task.physics_dt,
            )
            judge = LandingEvaluator(task.num_envs, task.device)
            judge.consume(
                1,
                0.01,
                truth,
                torch.zeros(task.num_envs, dtype=torch.bool),
                torch.ones(task.num_envs),
            )
            failures.append(judge.failure.clone())
            now = task._sim_step_counter * task.physics_dt
            packet = task._sensor_packet(now, 0.02)
            estimate = ObservationProvider(task.vehicle).update(packet, now + 0.02)
            supervisor = Supervisor(task.num_envs, task.device)
            supervisor.step(estimate, 0.12)
            memory = ControlMemory.zeros(task.num_envs, task.device)
            observation = ObservationEncoder(task.vehicle).encode(
                estimate, memory, torch.full((task.num_envs,), 10.0)
            )
            packets.append(
                [
                    *vars(packet.body).values(),
                    *vars(packet.deck).values(),
                    packet.imu_acc_w,
                    packet.predicted_acc_w,
                    packet.valid,
                ]
            )
            observations.append(observation)
            actions.append(baseline_action(observation))
            authorities.append(supervisor.authority.clone())
    finally:
        matrix.copy_(original_force)
        task.trajectory.amplitude.copy_(original_amplitude)
    assert not failures[0].any() and failures[1].all()
    for a, b in zip(packets[0], packets[1]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    for pairs in (observations, actions, authorities):
        torch.testing.assert_close(pairs[0], pairs[1], atol=0, rtol=0)
    for key, value in original_native.items():
        torch.testing.assert_close(value, task.get_debug_state()[key], atol=0, rtol=0)
    assert task.sim.current_time == time_before
    return dict(
        run_completed=True,
        actual_sensor_truth_future_boundary="PASS",
        packet_encoder_action_authority_equal=True,
        truth_evaluator_changed=True,
        physics_steps=0,
        truth_cache_restored=True,
        policy_evaluation=False,
    )


def main():
    """Verify ten full/subset resets, native readback and 256 ordinary policy intervals."""
    if args.authority_only:
        return check_public_authority()
    if args.state_boundary_only:
        return check_state_boundary()
    import torch
    from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA

    task = env.unwrapped
    if args.describe_model:
        env.reset(seed=args.seed)
        com = task.robot.data.body_com_pos_b[:, 0].clone()
        difference = (
            (task.robot.data.root_link_lin_vel_w - task.robot.data.root_lin_vel_w)
            .abs()
            .max()
        )
        assert not com.count_nonzero() and float(difference) == 0.0
        return dict(
            run_completed=True,
            vehicle="SIM_MODEL_ONLY",
            reference_point="root_link_actor_frame",
            mass_kg=float(task.mass),
            inertia_b_kg_m2=task.executor.inertia[0].tolist(),
            root_link_to_com_m=com.tolist(),
            com_frame_quaternion=task.robot.data.body_com_quat_b[:, 0].tolist(),
            legacy_velocity_alias_difference=float(difference),
            formal_trajectory_change_due_to_point_fix=False,
        )
    ids = torch.tensor([15, 1] if args.num_envs == 16 else [0], device=task.device)
    other = torch.tensor(
        [i for i in range(args.num_envs) if i not in ids.tolist()],
        device=task.device,
        dtype=torch.long,
    )
    first = None
    action = torch.zeros(args.num_envs, 4, device=task.device)
    task.cfg.log_mode = "train"
    for cycle in range(10):
        t = task.sim.current_time
        obs, _ = env.reset(seed=args.seed)
        assert task.sim.current_time == t
        assert obs["policy"].shape == (args.num_envs, OBS_SCHEMA.dim)
        if first is None:
            first = obs["policy"].clone()
        else:
            torch.testing.assert_close(obs["policy"], first, atol=0, rtol=0)
        assert (task.get_debug_state()["deck_twist"] == 0).all()
        for _ in range(cycle + 2):
            env.step(action)
        before = task.get_debug_state()
        env.reset(seed=args.seed, options={"env_ids": ids})
        after = task.get_debug_state()
        assert (
            task.sim.current_time == t + (cycle + 2) * task.step_dt
            or abs(task.sim.current_time - t - (cycle + 2) * task.step_dt) < 1e-6
        )
        assert (after["deck_twist"][ids] == 0).all()
        for key in before:
            torch.testing.assert_close(
                before[key][other], after[key][other], atol=0, rtol=0
            )
    if args.reset_only:
        return dict(run_completed=True, seeded_partial_reset="PASS")
    env.reset(seed=args.seed)
    resets = 0
    for _ in range(256):
        before = task._sim_step_counter
        obs, reward, term, trunc, info = env.step(action)
        assert task._sim_step_counter - before == 4
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
        assert not trunc.any()
        debug = task.get_debug_state()
        torch.testing.assert_close(
            debug["deck_pose"], task.driver.targets, atol=1e-5, rtol=0
        )
        continuing = ~term
        torch.testing.assert_close(
            debug["deck_twist"][continuing],
            task.driver.twist[continuing],
            atol=2e-4,
            rtol=0,
        )
        resets += int(term.sum())
    # Check actual official wrapper on intrinsic deadline via an ordinary full-length rollout.
    from isaaclab_rl.rl_games import RlGamesVecEnvWrapper

    wrapper = RlGamesVecEnvWrapper(
        env, rl_device="cpu", clip_obs=float("inf"), clip_actions=1.0
    )
    wrapper.reset()
    for _ in range(250):
        _, _, done, info = wrapper.step(action)
        if done.any():
            assert "time_outs" not in info or not info["time_outs"].any()
    from quadcopter_waypoint.landing_v2.training import create_rlgames_wrapper

    cut_wrapper = create_rlgames_wrapper(env, "cpu")
    cut_wrapper.terminal_value = lambda x: x[:, 2] + 4.0
    cut_wrapper.reset()
    descent = action.clone()
    descent[:, 2] = -1
    descent[:, 3] = 1
    for _ in range(10):
        cut_wrapper.step(descent)
    task.request_external_truncation(ids)
    reset_obs, corrected_reward, done, cut_info = cut_wrapper.step(descent)
    cut = cut_info["external_truncation"]
    assert done[ids].all() and not cut_info["time_outs"].any()
    terminal = cut_info["terminal_observation"]
    torch.testing.assert_close(
        corrected_reward[cut] - task.reward_buf[cut],
        0.99 * (terminal[cut, 2] + 4.0) / 0.01,
    )
    assert (terminal[cut, 2] - reset_obs["obs"][cut, 2]).abs().min() > 0.001
    from quadcopter_waypoint.landing_v2.baselines import baseline_action

    signatures = []
    for mode, override in (("train", False), ("eval", True), ("debug", False)):
        task.set_profile("static_easy", list(range(145, 145 + args.num_envs)))
        task.cfg.log_mode = mode
        observation, _ = env.reset(seed=145)
        rows = []
        for step in range(160):
            chosen = baseline_action(observation["policy"])
            if override:
                taken = (
                    observation["policy"][:, OBS_SCHEMA.slices["supervisor"]][
                        :, 2:
                    ].sum(-1)
                    > 0.5
                )
                chosen[taken] = chosen.new_tensor([1.0, -1.0, 1.0, -1.0])
            observation, reward, term, trunc, info = env.step(chosen)
            debug = task.get_debug_state()
            rows.append(
                torch.cat(
                    (debug["robot_pose"], debug["robot_twist"], reward[:, None]), dim=-1
                ).clone()
            )
        signatures.append(torch.stack(rows))
    torch.testing.assert_close(signatures[0], signatures[1], atol=0, rtol=0)
    torch.testing.assert_close(signatures[0], signatures[2], atol=0, rtol=0)
    return dict(
        run_completed=True,
        log_modes_and_ignored_actions="PASS",
        external_cut_terminal_next="PASS",
        CPU_physics_reset="PASS",
        num_envs=args.num_envs,
        reset_cycles=10,
        ordinary_steps=256,
        automatic_resets=resets,
        wrapper_intrinsic_deadline="PASS",
        obs_dim=OBS_SCHEMA.dim,
        motion_envelope=task.trajectory.check_envelope(),
        legacy_imports=[
            x for x in __import__("sys").modules if "quadrotor_ship_landing_" in x
        ],
    )


result = dict(run_completed=False)
try:
    result = main()
except Exception as error:
    result.update(runtime_error=str(error), traceback=traceback.format_exc())
    traceback.print_exc()
finally:
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    env.close()
    app.close()
