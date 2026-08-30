# Continuous-Stage PX4-Compatible Landing Task Contract

> Scope: S3 independent task contract plus S4 1-env deterministic, S5 16-env GPU vectorization, S6 off-center moving/rotating contact-point compensation evidence, and the recorded S7 PPO sanity failure. S7 does not establish learned-policy performance. This document does not claim S11 robustness/rotating-yaw campaign evidence, SITL, HIL, or real-vehicle evidence.

## Task identity and inheritance boundary

```text
directory: quadrotor_ship_landing_px4_continuous_stage
class: QuadcopterShipLandingPx4ContinuousStageEnv
cfg: QuadcopterShipLandingPx4ContinuousStageEnvCfg
task ID: Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0
```

The task inherits the frozen `QuadcopterShipLandingPx4HierarchicalEnv` only to reuse the physical deck entity, PX4-like control backend, logging infrastructure, and historical deterministic failure taxonomy. The old M2 source is not modified. S3 overrides only the contracts that intentionally change: 4-D high-level action/reference construction, observation index 15, continuous reward shaping, terminal attitude reference, and the new task's relative-angular-velocity success predicate.

## Action semantics

```text
a[..., 0:3] = normalized deck-relative XYZ action
a[..., 3]   = normalized continuous landing-stage action
```

The XYZ action is mapped by `map_stage_conditioned_relative_velocity()` and then limited by `limit_stage_conditioned_reference_slew()`. The fourth action is never passed to the old `normalized_action_to_relative_velocity()` adapter and never represents roll/pitch/yaw, body rate, torque, thrust, or motor command.

## Observation semantics

The observation remains 22-D:

```text
0:3    root linear velocity, body
3:6    root angular velocity, body
6:9    projected gravity
9:12   deck relative position, body
12:15  deck surface velocity world - UAV root velocity world
15     current filtered landing stage
16:19  deck normal, body
19:22  deck angular velocity - UAV angular velocity, body frame
```

At policy inference time `o_t[15]` is the filtered stage produced by the previous policy step, i.e. `o_{t+1}[15] = s_t`.

## Caller-owned reset and update state

The new task explicitly owns:

```text
_landing_stage
_previous_relative_velocity_ref_d
_previous_attitude_reference_wxyz
_previous_deck_heading_w
```

Episode reset is deterministic:

```text
landing_stage = 0
previous_relative_velocity_ref_d = 0
previous_attitude_reference_wxyz = current UAV attitude
previous_deck_heading_w = current valid deck heading, otherwise world +x
```

Stage is updated once per policy step at 25 Hz (`decimation=4`, `step_dt=0.04 s`) using the S2 low-pass plus explicit rate limiter with `tau=0.20 s` and `rate=2.0 1/s`. No hard stage/FSM threshold is introduced.

## Relative-reference construction

```text
4-D action
-> normalized_stage_action
-> filter_landing_stage
-> map_stage_conditioned_relative_velocity
-> limit_stage_conditioned_reference_slew
-> deck_contact_point_velocity
-> deck_relative_to_world_velocity
-> world_to_ned_velocity
```

The slew limiter acts only on the policy-relative component. Exact rigid-body `v_deck + omega x r` feedforward is reused from `px4_reference_adapter.py` and is not duplicated or delayed by the relative-reference slew limiter.

## Terminal-attitude construction

Signed clearance comes from `_contact_kinematics()["surface_clearance"]`. Deterministic yaw/heading comes from `deck_heading_world()` and remains caller-owned.

At the 25 Hz reference layer:

```text
velocity reference + state + deterministic deck heading
-> q_vel from VectorizedPx4LikeController velocity-control math
-> alpha = terminal_alignment_weight(stage, signed clearance)
-> shortest_quaternion_slerp(q_vel, q_deck, alpha)
-> limit_attitude_tilt(..., 35 deg)
-> limit_attitude_reference_rate(..., dt=0.04, max_rate=(2.0,2.0,1.5))
-> q_ref
```

The 100 Hz controller receives optional `q_ref` for its existing attitude/rate/moment loop. RL never outputs attitude.

## Controller integration and backward compatibility

`VectorizedPx4LikeController` may gain additive APIs to expose the normal velocity-controller attitude and to accept an optional external attitude reference. Calling existing `compute(...)` without the optional reference must preserve old numerical thrust/moment/body-rate behavior. Existing M2 does not pass the new argument.

## Success migration

Only this new task replaces the old absolute UAV angular-speed safe-contact metric with:

```text
omega_rel^W = omega_uav^W - omega_deck^W
relative_ang_vel_norm = ||omega_rel^W||
relative_ang_vel_norm < 1.50 rad/s
```

All other frozen first-version safe-contact terms remain unchanged: deck contact, no ground contact, effective deck inclusion, horizontal error < 0.12 m, no hard contact, normal relative speed < 0.55 m/s, tangential relative speed < 0.30 m/s, body/deck normal angle < 12 deg, world upright > 0.90, penetration <= 0.025 m, 3-step hold, and first-contact precision. Stage never enters success/failure predicates.

## Reward migration

The new task does not call the inherited hard-`can_land` reward implementation. Its S3 reward structure is continuous:

- always active: horizontal/deck tracking, relative-velocity matching, flight attitude feasibility, progress/time efficiency, physical safety shaping;
- stage/alpha weighted: descent progress, terminal tangential speed, contact precision, terminal attitude alignment, relative angular alignment;
- smoothness metrics: `delta_stage`, `delta_relative_velocity_reference`;
- terminal: settled landing bonus, hard-contact / ground-crash / deck-miss penalties.

No `if can_land`, `torch.where(can_land, ...)`, or `align_success` binary decision gate controls descent/terminal reward. Existing inherited coefficients with matching physical meaning are reused. New coefficients without preregistered values (`delta_stage`, terminal attitude alignment, relative angular alignment) are explicit and default to zero until preregistered before S7 PPO sanity.

## Diagnostics

Step/reference diagnostics include:

```text
stage_raw, stage_filtered, delta_stage
V_t, V_down, V_up
relative_velocity_target_d, relative_velocity_reference_d, relative_reference_delta
deck_contact_velocity_w, velocity_reference_w
terminal_alpha, deck_heading_w
q_vel, q_ref, q_deck
terminal_attitude_conflict_angle, terminal_attitude_tilt_saturated, attitude_reference_rate
relative_angular_velocity, relative_angular_speed
```

Episode buffers/logging reserve stage mean/std/min/max, stage variation/saturation ratio, reference variation, velocity tracking error, alpha mean/max, tilt saturation ratio, attitude conflict mean/max, attitude-reference-rate max, and relative angular speed at contact/terminal. All operations remain vectorized over environments.

## PPO configuration

The new task has a separate RL-Games config with:

```text
load_checkpoint = false
load_path = ""
network = [64, 64], ELU
run name = quadcopter_ship_landing_px4_continuous_stage
```

The old 22D->3D M2 checkpoint is never loaded or semantically reinterpreted for the new 22D->4D policy.

## S3 PASS gate

S3 passes only if the independent task is registered with `action_space=4`, `observation_space=22`, `decimation=4`; all action/stage/reference/attitude/success/reward boundaries above are implemented; old M0/M1, Fixed-Stage M2 and historical PhysicalDeckAttitude source semantics remain unchanged; controller default behavior is numerically compatible; targeted tests, full regression, and `git diff --check` pass.

## S4 deterministic smoke evidence

S4 was executed after S3 PASS with:

```text
script   = scripts/rl_games/check_px4_continuous_stage_smoke.py
task ID  = Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0
num_envs = 1
seed     = 42
physics  = 100 Hz
policy   = 25 Hz
output   = logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/s4_deterministic_smoke_seed42.json
```

Execution command:

```bash
PYTHONPATH=source/quadcopter_waypoint \
/home/j/anaconda3/envs/env_isaaclab/bin/python \
scripts/rl_games/check_px4_continuous_stage_smoke.py \
--num_envs 1 --headless \
--output logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/s4_deterministic_smoke_seed42.json
```

All nine scripted cases passed: static hover, stage ramp, constant XY deck, heave tracking, normal descent stage ramp, roll/pitch terminal-attitude blend, static yaw heading, off-center contact-point interface, and recovery. Global gates were `NaN/Inf=0`, `ground crash=0`, finite reward path, controller saturation ratio 0 in every case, and `max |delta_stage| = 0.08`, matching the frozen `2.0 1/s * 0.04 s` policy-step limit.

Interface evidence includes: low-stage `V_down=0`; high-stage relative normal reference `-0.2370 m/s`; recovery stage `0.9880 -> 0.00158` with positive relative normal reference `+0.2100 m/s`; maximum terminal alpha `0.8693`; maximum q_ref tilt `5.276 deg`; maximum attitude-reference rate approximately `[0.2255, 0.1803, 0.0089] rad/s`; static deck/q_vel/q_ref heading approximately `+15 deg`; off-center contact-point feedforward correction `0.00536 m/s`. The largest velocity-tracking error occurred in the terminal-attitude blend case at approximately `0.968 m/s`; it remained finite with zero controller saturation and no hard/ground contact, so S4 basic-stability gate passes while this diagnostic is carried forward to S5/S6 rather than tuned away in S4.

```text
targeted S4 regression = 71 passed
full regression        = 171 passed + 21 subtests
pre-S4 baseline        = 167 passed + 21 subtests
added S4 tests         = 4
git diff --check       = PASS
frozen historical source diff = 0
```

This is only interface/smoke evidence. It does not establish center-vs-contact-point superiority or rotating-yaw performance; those remain S6 and S11. The next gate is S5 16-env GPU Continuous-Stage smoke. PPO, checkpoint training/loading, SITL, ROS2, HIL, and real-vehicle work remain out of scope until their later gates.

## Supplementary deterministic full-landing evidence

This is supplementary demonstration evidence only, not a new formal gate. The scenario is a static level deck with `num_envs=1`, `seed=42`, `physics=100 Hz`, `policy=25 Hz`, and a frozen initial landing-surface clearance of `0.25 m`. The high-level commands are deterministic scripted actions; no PPO runner, checkpoint, or learned policy is used.

The demo script is `scripts/rl_games/run_px4_continuous_stage_full_landing_demo.py`. Its `first-contact latch + contact_settle seating reference` is demonstration-side scripted action logic only. It is not part of the production policy, Reference Adapter, PX4-like controller, contact detector, or landing-success contract. Production safety/success thresholds remain unchanged.

Two repeated `seed=42` runs of the same `0.25 m` scenario produced identical first-contact and final terminal metrics. First safe contact occurred at policy step 104 with horizontal error `5.07e-6 m`, normal relative speed `0.00812 m/s`, tangential relative speed `0.00501 m/s`, relative angular speed `0.12173 rad/s`, `safe_contact=true`, `hard_contact=false`, and `ground_crash=false`. Settled landing occurred at policy step 119 with horizontal error `5.14e-5 m`, normal relative speed `0.000641 m/s`, tangential relative speed `0.000791 m/s`, relative angular speed `0.03062 rad/s`, `settle_hold=3/3`, and `landing_success=true`.

Reproduction note: the previously recorded `v6` evidence also used `initial_clearance_m=0.25`. An invocation with `0.45 m` was therefore a different initial condition and terminated without a detected deck contact before episode end; it is not counted as a repeat of the `v6` scenario. The demo default is now frozen to the actually validated `0.25 m` case so no-argument reproduction matches the recorded evidence.

```text
full-landing contract tests = PASS
deterministic repeatability = PASS (two identical terminal metric sets)
S4 no-video regression      = 9/9 cases PASS
full regression             = 176 passed + 21 subtests
git diff --check            = PASS
```

This supplementary evidence does not replace S5 16-env vectorization validation, S6 moving/rotating contact-point benchmark, S11 rotating-yaw benchmark, PPO evidence, or real-world evidence.

## S5 16-env GPU smoke evidence

S5 was executed on `cuda:0` with `num_envs=16`, `seed=42`, `physics=100 Hz`, `policy=25 Hz`, and deterministic batched scenario assignment. The smoke uses the production Continuous-Stage task/reference/controller path and does not run or load PPO/checkpoints.

All required stage/reference/attitude tensors had first dimension 16, stayed on CUDA with `torch.float32`, and remained finite. Global `max |delta_stage| = 0.0799999982`, satisfying the frozen `2.0 1/s * 0.04 s = 0.08` limit. ENU-to-NED reference reconstruction error was exactly `0.0` in the recorded run.

Cross-env isolation passed for three targeted perturbations: env 14 recovery changed only its own stage/reference state; envs 10–11 terminal roll/pitch references did not contaminate the other 14 envs; and env 13 off-center target-contact-point modification left all other contact points unchanged. A partial reset of env 3 also left non-reset stage/reference/attitude/contact/controller state unchanged while clearing only env 3, so `cross_env_contamination=false` and `partial_reset_isolated=true`.

The global maximum velocity-tracking error was `1.00960 m/s` in env 10 (`terminal_attitude_roll`). This is recorded as a diagnostic, not a new tuning threshold; controller gains were not modified. The global maximum attitude-reference component rate was `1.50000 rad/s` in env 12 (`static_yaw_15deg`), matching the frozen yaw rate bound. Global controller saturation ratio was `0.0`; `NaN/Inf=false`, `ground_crash=false`, controller/reward paths were finite, and no numerical explosion was observed. Runtime values are smoke diagnostics only, not performance claims.

```text
S5 contract tests             = 5 passed
full regression               = 181 passed + 21 subtests
git diff --check              = PASS
frozen historical source diff = 0
S5 status                     = PASS
NEXT                          = S6 (not executed here)
```

S5 establishes vectorized execution correctness/isolation only. It does not by itself establish moving/rotating-deck superiority, contact-point-compensation benefit, PPO quality, SITL/HIL, or real-world deployment.

## S6 off-center contact-point compensation benchmark evidence

S6 was executed on 2026-08-30 with `seed=42`, `device=cuda:0`, deterministic scripted motion, no training, and no learned checkpoint. The preregistered benchmark is defined in `docs/contact_point_compensation_benchmark_contract.md` and implemented by `scripts/rl_games/benchmark_contact_point_compensation.py`.

The pure kinematic matrix contains zero-omega and zero-offset negative controls, pure yaw at `+10/+20/-20 deg/s`, the canonical `omega_z=+0.35 rad/s` case, pure roll/pitch off-center cases, and a combined translation/heave/3-axis angular-motion case. The proposed path calls the production `deck_contact_point_velocity(...)`; the independent oracle uses `v_center + torch.cross(omega_w, r_world)` only inside the benchmark/test evidence.

```text
analytic oracle max component error = 1.4901161e-08 m/s
mean center reconstruction error     = 0.04735394 m/s
max center reconstruction error      = 0.07827561 m/s
mean proposed reconstruction error   = 1.0040428e-08 m/s
max proposed reconstruction error    = 1.5253518e-08 m/s
mean-error relative reduction        = 99.9999788 %
```

Canonical flat-deck yaw case:

```text
r_d                         = [0.20, 0.00, 0.02] m
omega_w                     = [0.00, 0.00, +0.35] rad/s
expected omega x r          = [0.00, +0.07000000, 0.00] m/s
production equivalent       = [0.00, +0.07000002, 0.00] m/s
absolute component error    = 1.4901161e-08 m/s
```

This confirms the ENU/right-hand-rule sign: positive yaw with a positive deck-x lever arm produces positive world-y contact velocity. Both negative controls reconstruct exactly at float32 precision, while every preregistered non-zero `omega` + non-zero lever-arm case exhibits the expected center-velocity omission.

A paired 80-step deterministic closed-loop smoke used identical initial state, deck trajectory, off-center target (`x=+0.20 m`), zero deck-relative XYZ action, terminal-stage command, controller, and physics. The only feedforward difference was center velocity versus the contact-point rigid-body velocity. The deck included XY translation, heave, small roll/pitch motion, and dynamic yaw at `+20 deg/s`.

```text
center RMS target-contact velocity error   = 0.18878890 m/s
contact RMS target-contact velocity error  = 0.15783816 m/s
relative reduction                         = 16.3944 %

center RMS contact relative velocity       = 0.18503185 m/s
contact RMS contact relative velocity      = 0.16087196 m/s
relative reduction                         = 13.0571 %

center terminal tangential rel speed       = 0.25202546 m/s
contact terminal tangential rel speed      = 0.22595103 m/s
max contact attitude-reference yaw rate    = 0.34929198 rad/s
controller saturation ratio                = 0.0 / 0.0
NaN/Inf                                    = false
ground crash                               = false
```

The proposed run has higher controller-relative `velocity_reference - vehicle_velocity` RMS than the center baseline because it tracks the physically correct, more demanding reference; therefore S6 scientific comparison uses the independent target-contact velocity and surface-relative-velocity metrics rather than treating controller-reference error alone as superiority evidence.

```text
S6 targeted tests              = 8 passed
full regression                = 189 passed + 21 subtests
git diff --check               = PASS
frozen historical source diff  = 0
S6 status                      = PASS
S7 status                      = FAIL
NEXT                           = S7 diagnosis-only
```

S7 subsequently ran the frozen 64-env / seed42 / 30-iteration scratch PPO sanity contract. Fixed seed145 / 256-episode deterministic evaluation produced zero settled/contact success at epoch0/10/20/30. Epoch30 improved terminal XY error to `0.4550 m` and normalized return to `-0.1987`, but remained `95.31%` timeout dominated; stage/reference/controller diagnostics stayed finite and controller saturation remained zero. Therefore S7 failed the clear/stable physical-learning-signal gate and S8 remains blocked. The complete checkpoint hashes, evaluation table, and failure taxonomy are recorded in `docs/continuous_stage_ppo_sanity_contract.md`.

S6 continues to support the thesis claim that known rigid-body contact-point motion should be embedded analytically in the high-level reference chain rather than relearned by the policy. S7 does not yet establish learned-policy quality, broad rotating-deck robustness, SITL/HIL, or real-world deployment.
