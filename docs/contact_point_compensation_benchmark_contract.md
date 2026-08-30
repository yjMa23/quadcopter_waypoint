# S6 Contact-Point Compensation Deterministic Benchmark Contract

## 1. Scope and scientific question

This document freezes S6 of the first innovation before benchmark implementation.

The high-level policy remains a **high-level landing reference planner**. It outputs only:

```text
3-D deck-relative velocity
+
continuous landing stage
```

Known rigid-body geometry is handled analytically before the existing Reference Adapter and PX4-like low-level controller. S6 does not introduce thrust, torque, motor, attitude, or yaw RL actions.

The scientific question is:

> For an off-center landing point on a moving and rotating deck, does explicit rigid-body contact-point compensation reconstruct the target landing-point velocity correctly, and does that more accurate feedforward reference improve deterministic terminal relative-velocity tracking compared with using only deck-center velocity?

S6 is deterministic evidence for:

```text
contact-point rigid-body compensation
```

It is not evidence that RL learned rigid-body kinematics.

## 2. Frozen frames and rigid-body equations

Frames are frozen as:

```text
world frame = ENU
 deck frame = D
 PX4 frame  = NED
```

Let `r_d` be the target contact-point offset expressed in deck frame D. The corresponding world point is

```text
p_contact_w = p_deck_w + R_wd r_d
```

The exact rigid-body contact-point velocity in world/ENU is

```text
v_contact_w = v_deck_center_w
            + omega_deck_w x (p_contact_w - p_deck_w)
```

The production high-level velocity reference is

```text
v_uav_ref_w = v_contact_w + R_wd v_rel_d
```

and then uses the existing ENU -> PX4 NED conversion.

All angular velocities used by the rigid-body equation are world-frame angular velocities. For roll/pitch/yaw scripted motion, the benchmark must use the existing exact XYZ Euler-rate-to-world-angular-velocity transform rather than treating `[roll_dot, pitch_dot, yaw_dot]` as a world vector.

## 3. Compared methods

### Method A: center-velocity baseline

```text
v_ff_center = v_deck_center_w
```

This intentionally omits the rotational point term `omega x r`.

The benchmark must not add a production configuration switch for this baseline. The baseline is constructed only inside the S6 benchmark. In closed loop, deck physics remains identical to the proposed run; only the angular component provided to the reference feedforward path is omitted so the resulting feedforward is exactly the center velocity.

### Method B: proposed contact-point compensation

```text
v_ff_contact = v_deck_center_w
             + omega_deck_w x (p_contact_w - p_deck_w)
```

The proposed path must call the production function:

```text
deck_contact_point_velocity(...)
```

The benchmark must not reimplement a second production adapter.

## 4. Independent oracle

The benchmark ground truth is independently constructed from rigid-body state:

```text
r_world = p_contact_w - p_deck_w
v_true_contact = v_center + torch.cross(omega_w, r_world, dim=-1)
```

`torch.cross` is an S6 benchmark/test oracle only. It must not replace the production implementation.

Primary errors are:

```text
error_center  = ||v_center - v_true_contact||
error_contact = ||v_contact_proposed - v_true_contact||
```

For the proposed path, the required numerical gate is float32-level agreement with the independent oracle. The preregistered tolerance is:

```text
max absolute component error <= 1.0e-6 m/s
```

If the actual project/device float32 behavior requires relaxation up to `1.0e-5`, the reason must be recorded before changing the gate; results must not be case-selected.

## 5. Frozen deterministic matrix

Seed and device contract:

```text
seed   = 42
device = cuda:0
training/checkpoint = forbidden
```

The first S6 matrix is intentionally small and fixed.

### Negative controls

- `C0_zero_omega_offset`: `omega = 0`, `r != 0`; center and proposed must match.
- `C1_zero_offset_omega`: `omega != 0`, `r = 0`; center and proposed must match.

### Pure yaw, off center

- `Y0_yaw_rx_10degps`: `r_d = [+0.20, 0, contact_z]`, `yaw_rate = +10 deg/s`.
- `Y1_yaw_rx_20degps`: `r_d = [+0.20, 0, contact_z]`, `yaw_rate = +20 deg/s`.
- `Y2_yaw_ry_minus20degps`: `r_d = [0, +0.15, contact_z]`, `yaw_rate = -20 deg/s`.
- `Y3_canonical_yaw`: flat deck, approximately `r_d=[+0.20, 0, contact_z]`, `omega_w=[0,0,+0.35] rad/s`; expected rotational correction magnitude is approximately `0.07 m/s` and its ENU direction follows the right-hand rule.

### Roll/pitch, off center

- `R0_roll_yz_offset`: non-zero roll angular velocity with non-zero deck-frame `y/z` offset.
- `P0_pitch_xz_offset`: non-zero pitch angular velocity with non-zero deck-frame `x/z` offset.

### Combined motion

- `M0_combined`: non-zero XY deck translation, heave velocity, roll/pitch/yaw angular velocity, and mixed XY off-center target.

The benchmark may add diagnostics but must not delete or weaken any preregistered case after observing results.

## 6. Canonical yaw sign expectation

For a flat ENU deck with

```text
r_world = [+0.20, 0, contact_z_offset]
omega_w = [0, 0, +0.35] rad/s
```

and the contact point at the same deck-plane height used by the task, the XY rotational term is

```text
omega x r = [0, +0.07, 0] m/s
```

up to the negligible/known deck-plane z offset contribution. Positive world/ENU yaw therefore moves a positive-x off-center point toward positive world y.

The JSON must report:

```text
expected omega_cross_r
production omega_cross_r equivalent
absolute error
```

## 7. Primary S6 metrics and PASS logic

Primary metrics are kinematic, not landing-success metrics:

```text
per case:
  center reconstruction error
  proposed reconstruction error
  absolute improvement
  relative reduction

global:
  mean center error
  max center error
  mean proposed error
  max proposed error
```

Required kinematic gates:

- analytic oracle finite;
- both negative controls pass;
- pure yaw sign/frame passes;
- roll sign/frame passes;
- pitch sign/frame passes;
- combined motion is finite;
- production proposed path matches the independent rigid-body oracle within tolerance;
- every valid case with both `omega != 0` and non-zero lever arm shows the expected non-zero center-baseline omission;
- no case is removed or retuned after results are observed.

## 8. Deterministic closed-loop smoke

After the kinematic evidence is valid, the benchmark runs paired deterministic closed-loop smoke with the same:

```text
initial robot state
deck trajectory
target contact point
high-level relative action
continuous landing stage
terminal attitude guidance
PX4-like controller
physics
seed
```

Only feedforward differs:

```text
center velocity
vs
contact-point rigid-body velocity
```

The benchmark must not change controller gains, reward coefficients, success thresholds, contact thresholds, or production physics.

At minimum the closed-loop section includes a moving/rotating off-center case with dynamic yaw (`yaw(t)`, `omega_z != 0`). The preferred scripted action is zero deck-relative velocity at a fixed continuous stage so the experiment isolates deck-motion feedforward.

Closed-loop diagnostics record:

```text
RMS and max velocity tracking error
RMS and max contact-point relative velocity
terminal normal relative speed
terminal tangential relative speed
terminal alpha
terminal attitude conflict
attitude reference rate
relative angular speed
controller saturation
hard contact
ground crash
finite/nonfinite
```

Dynamic-yaw gates additionally require:

```text
deck heading continuity
q_ref finite and normalized
attitude reference component rate <= 1.5 rad/s
omega_z x r sign correct
```

Landing success percentage is not an S6 primary gate.

If closed-loop physics is unstable, the evidence is retained and S6 stops; controller tuning to make the benchmark pass is forbidden.

## 9. JSON artifact

Default runtime output:

```text
logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/
s6_contact_point_compensation_seed42.json
```

The report includes task id, seed, device, benchmark cases, per-case rigid-body inputs/oracle/predictions/errors, global error statistics, paired closed-loop diagnostics, gates, and final status. Runtime logs stay ignored when covered by `.gitignore`; they are not force-added.

## 10. S6 global PASS gate

S6 is PASS only when all of the following are true:

```text
analytic oracle PASS
zero-omega negative control PASS
zero-offset negative control PASS
pure yaw sign/frame PASS
roll sign/frame PASS
pitch sign/frame PASS
combined motion finite
production contact-point path matches rigid-body oracle
center baseline exhibits the expected omega x r omission
proposed reconstruction error is near numerical tolerance
no NaN/Inf
no controller explosion
no ground crash in required closed-loop smoke
attitude reference finite / normalized / rate bounded
full regression PASS
git diff --check PASS
historical task source unchanged
```

On any failure, S6 remains FAIL, evidence is preserved, and execution stops before S7/PPO.
