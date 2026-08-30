# S7-Diagnosis-2 — Terminal Force / Attitude Authority Diagnosis

> Project: `/home/j/Isaac_RL_Projects/quadcopter_waypoint`
> Frozen on: 2026-08-30
> Starting commit: `daa7176`
> Scope: diagnosis only. `S7 = FAIL`, `S8 = BLOCKED`, `S7 retry allowed = NO` remain frozen.

## 1. Scientific question

This diagnosis tests whether the previously observed D4 tracking divergence is caused by the training surrogate combining a velocity-loop-derived thrust/specific-force magnitude with an externally overridden terminal attitude direction.

The primary causal question is:

```text
terminal attitude override
→ velocity-required thrust-direction conflict
→ specific-force vector mismatch
→ velocity-tracking degradation
→ horizontal drift / no contact
```

A second question is whether the frozen moving/rotating-deck reference chain can reach physical contact when pre-contact velocity-loop attitude authority is retained, and whether the existing terminal attitude guidance can settle after first deck contact when activated only as a diagnostic oracle.

This is not a claim about exact PX4 production behavior. It diagnoses only the current training surrogate semantics:

```text
velocity-derived force magnitude
+
externally supplied attitude direction
```

## 2. Frozen task and runtime

```text
task = Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0
envs = 1
device = cuda:0
seed = 145
training = none
checkpoint loading = none
```

The runner must reuse the existing moving/rotating deck setup, initial placement, scripted 3-D relative-velocity action, monotonic stage schedule, contact-point compensation, PX4-like controller, physics stepping, and contact diagnostics from the preceding S7 diagnosis wherever possible.

The high-level action remains exactly:

```text
[a_t1, a_t2, a_n, a_stage] ∈ R^4
```

The runner must never write directly to `_landing_stage`.

## 3. Counterfactual cases

All three cases use the same task, seed, initial state, 4-D action, stage schedule, relative-velocity references, stage filter/rate limit, reference slew, contact-point compensation, controller gains, physics, reward, success thresholds, and contact thresholds.

### Case A — `production_full_blend`

Use the production terminal attitude reference unchanged:

```text
q_velocity
→ production terminal blend / feasibility / rate limit
→ q_production
→ controller
```

This case must reproduce the prior D4 mechanism before the other cases are interpreted.

### Case B — `velocity_attitude_only`

Compute the production terminal path normally for logging, but substitute only the attitude reference actually passed to the controller:

```text
q_controller = q_velocity
```

The production task source must not be modified to implement this case.

### Case C — `contact_triggered_alignment_oracle`

```text
DIAGNOSTIC ORACLE ONLY
```

Before first physical deck contact is latched:

```text
q_controller = q_velocity
```

After first physical deck contact is latched:

```text
q_controller = q_production
```

The contact bit is a simulator-only diagnostic supervisor and is not a deployable method.

## 4. Force / attitude consistency metrics

Let the velocity loop request the limited desired specific force:

```text
f_vel
F = ||f_vel||
```

Let `b3_velocity` be the body-z direction implied by the velocity attitude reference, and `b3_controller_ref` the body-z direction implied by the attitude reference actually passed to the controller. Define the idealized force vector implied by retaining the velocity-derived magnitude under the substituted direction:

```text
f_ref = F * b3_controller_ref
```

Record at least:

```text
force_direction_conflict_angle = acos(b3_velocity · b3_controller_ref)
force_vector_mismatch = f_ref - f_vel
force_vector_mismatch_norm
horizontal_force_mismatch_norm
vertical_force_mismatch_abs
```

These quantities are diagnostic consistency measures, not an exact PX4 actuator-force reconstruction.

## 5. Required per-step diagnostics

Record at least:

```text
stage:
  raw stage
  filtered stage
  terminal alpha

attitude:
  q_velocity
  q_production_blend
  q_controller_ref
  deck attitude
  b3_velocity
  b3_controller_ref
  deck normal
  velocity/deck conflict angle
  velocity/controller-ref conflict angle
  controller-ref/deck angle
  attitude reference rate

force consistency:
  f_vel
  ||f_vel||
  f_ref
  force_direction_conflict_angle
  force_vector_mismatch_norm
  horizontal_force_mismatch_norm
  vertical_force_mismatch_abs

tracking:
  velocity reference
  current velocity
  velocity tracking error
  horizontal error
  surface clearance
  normal relative speed
  tangential relative speed

contact/outcome:
  first contact
  first-contact XY
  normal relative speed
  tangential relative speed
  relative angular speed
  body-deck angle
  contact impulse
  settled landing
  hard contact
  deck miss
  ground crash
  workspace crash
  timeout

controller:
  acceleration saturation
  tilt saturation
  thrust saturation
  body-rate saturation
  moment saturation
  NaN/Inf
```

## 6. Outcome taxonomy

### T1

```text
A: tracking divergence / no contact
B: tracking stable + reaches contact
C: reaches contact + successful settle
```

Conclusion: pre-contact terminal attitude authority handoff is the primary D4 cause.

### T2

```text
B: tracking stable + reaches contact
C: contact occurs but settle fails
```

Conclusion: D4 pre-contact cause confirmed, with a second post-contact terminal/contact bottleneck.

### T3

```text
B: still shows strong tracking divergence
```

Conclusion: terminal attitude override is not the sole primary cause; next diagnosis must target moving contact-point velocity/reference/controller coupling.

### T4

```text
B/C: reach contact stably but settling fails independent of attitude handoff
```

Conclusion: touchdown/contact physics dominates; next diagnosis is contact-focused.

## 7. Forbidden changes

This round must not change:

```text
reward coefficients
controller gains
stage filter
stage rate limit
velocity envelope
success threshold
contact threshold
production task semantics
Direct-RL thrust/torque action interface
learned attitude action
```

It must not run:

```text
PPO training
checkpoint evaluation as a policy source
S7 retry
100/200-iteration training
multi-seed training
S8
PX4 SITL
ROS2
HIL
real vehicle
```

## 8. Stop condition

1. If `production_full_blend` does not reproduce the prior D4 failure mechanism within deterministic tolerance, stop and report diagnosis reproducibility before interpreting Cases B/C.
2. Otherwise execute Cases B/C, classify T1/T2/T3/T4, synchronize the diagnosis result into the frozen S7 documents, run the full regression, and commit diagnosis code/tests/docs only.
3. Regardless of outcome, finish with:

```text
S0 = PASS
S1 = PASS
S2 = PASS
S3 = PASS
S4 = PASS
S5 = PASS
S6 = PASS
S7 = FAIL
S8 = BLOCKED
S7 retry allowed = NO
```

## 9. Executed result — 2026-08-30

The deterministic runtime executed on `cuda:0`, one environment, seed145, without training, checkpoint loading, production task changes, controller changes, reward changes, stage changes, or threshold tuning. Runtime artifacts are stored in the ignored directory:

```text
logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/
s7_terminal_authority_diagnosis/
```

### 9.1 Case A — production_full_blend

Case A reproduced the prior D4 mechanism:

```text
stage max                         = 0.9999999
terminal alpha max                = 1.0000
force direction conflict max      = 0.28328 rad  (16.23 deg)
force mismatch mean / max         = 0.9613 / 2.7692 m/s^2
horizontal mismatch mean / max    = 0.9590 / 2.7527 m/s^2
tracking preterminal mean         = 0.0355 m/s
tracking terminal mean            = 0.6390 m/s
tracking max                      = 1.2275 m/s
terminal XY                       = 1.9265 m
contact                           = false
settled                           = false
workspace crash                   = true
all controller saturation ratios  = 0
NaN/Inf                           = false
```

This satisfies the diagnosis reproducibility gate and is consistent with the preceding S7-Diagnosis D4 evidence.

### 9.2 Case B — velocity_attitude_only

With every frozen element unchanged except the attitude reference actually passed to the controller, pre-contact force-direction inconsistency nearly disappeared and contact became reachable:

```text
stage max                              = 0.9999999
terminal alpha max                     = 1.0000
production hypothetical conflict max   = 0.06186 rad  (3.54 deg)
controller force conflict max          = 0.01028 rad  (0.59 deg)
force mismatch mean / max              = 0.00588 / 0.09967 m/s^2
horizontal mismatch mean / max         = 0.00588 / 0.09967 m/s^2
tracking preterminal mean              = 0.0354 m/s
tracking terminal mean                 = 0.1161 m/s
tracking max                           = 0.3076 m/s
contact                                = true
first-contact XY                       = 0.03462 m
first-contact normal rel speed         = -0.04784 m/s
first-contact tangential rel speed     = 0.07691 m/s
first-contact relative angular speed   = 2.0444 rad/s
first-contact body/deck normal angle   = 0.00727 rad
first-contact safe_contact             = false
settled                                = false
deck miss after contact                = true
workspace crash                        = false
all controller saturation ratios       = 0
NaN/Inf                                = false
```

Thus preserving velocity-loop attitude authority before contact changes the outcome from large XY divergence/no-contact to physical deck contact under the same moving/rotating-deck reference and contact-point compensation chain.

### 9.3 Case C — contact_triggered_alignment_oracle

The simulator-only oracle retained the Case-B velocity attitude until first physical deck contact, then activated the existing production terminal attitude reference:

```text
tracking before contact mean            = 0.04682 m/s
force mismatch before contact mean      = 0.00205 m/s^2
first-contact XY                        = 0.03462 m
first-contact normal rel speed          = -0.04784 m/s
first-contact tangential rel speed      = 0.07691 m/s
first-contact relative angular speed    = 2.0444 rad/s
first-contact body/deck normal angle    = 0.00727 rad
first-contact safe_contact              = false
post-contact attitude conflict max      = 0.05712 rad  (3.27 deg)
tracking max                            = 0.3351 m/s
settled                                 = false
hard contact                            = false
ground crash                            = false
deck miss after contact                 = true
workspace crash                         = false
all controller saturation ratios        = 0
NaN/Inf                                 = false
```

The oracle therefore does not settle. Importantly, first contact is already outside the frozen `safe_contact` condition because relative angular speed is high even though translational touchdown speeds and the body/deck-normal angle are small. The current evidence does not yet distinguish whether the post-contact failure is dominated by angular-rate tracking, terminal attitude/rate composition, contact retention, or another touchdown-settle detail.

### 9.4 Causal diagnosis

```text
causal diagnosis = T2
```

Evidence chain:

```text
same stage / same terminal alpha
→ production attitude override creates body-z / specific-force direction conflict
→ specific-force mismatch is dominated by horizontal components
→ velocity tracking error rises strongly
→ horizontal position diverges
→ no contact + workspace crash

remove only the pre-contact attitude override
→ force mismatch collapses by roughly two orders of magnitude in the mean
→ tracking remains bounded
→ first contact occurs at XY ~= 3.46 cm
```

Therefore the pre-contact terminal attitude-authority handoff is confirmed as the primary cause of the original D4 divergence. However, Case C proves a second bottleneck remains after contact: the current terminal/contact pipeline does not satisfy the frozen settle condition.

Current decision:

```text
does current evidence justify terminal-interface redesign? = YES
```

This means only that a deployable final interface must preserve the velocity-loop force-direction authority needed before contact; it does **not** select or implement the final authority allocator in this round.

Next minimum step:

```text
post-contact attitude / angular-rate / settle diagnosis
```

The next round should isolate why first contact has `relative angular speed ~= 2.04 rad/s` and why contact is subsequently lost, without changing controller gains, contact thresholds, success thresholds, stage dynamics, or reward coefficients.

Frozen state remains:

```text
S7 = FAIL
S8 = BLOCKED
S7 retry allowed = NO
```

## 10. S7-Diagnosis-3 follow-up — Post-contact angular-rate / settle

The next deterministic diagnosis was executed with the same task, seed145, moving/rotating deck, pre-contact `q_velocity` authority, scripted stage/reference chain, controller, and contact physics. The full evidence is in `docs/post_contact_angular_rate_settle_diagnosis.md`.

At the exactly reproduced first contact (`XY=0.034619 m`, normal/tangential relative speed `-0.047841/0.076914 m/s`, body/deck-normal angle `0.007267 rad`), the **only** failed safe-contact predicate is `relative_angular_speed_ok`: relative angular speed is `2.044403 rad/s` against the frozen `1.50 rad/s` threshold.

A one-shot diagnostic angular-velocity match makes the relative angular speed exactly zero and immediately changes `safe_contact` to true, but the episode still reaches only `settle_hold_steps=1`; relative angular speed later regrows to `3.177802 rad/s`, contact is lost/regained, and the run ends in deck miss. A stronger held oracle keeps relative angular speed at mean/max `0.002643/0.005286 rad/s`; all non-angular predicates pass while contact exists, yet physical contact is lost before the settle hold completes.

Formal follow-up classification:

```text
S7-Diagnosis-3 = U4
most likely second bottleneck = contact retention / contact physics / settle semantics
first-contact angular-rate bottleneck = PARTIAL
justify deployable angular-rate/authority redesign now = NO
```

The Diagnosis-2 conclusion remains unchanged: the final deployable interface must preserve pre-contact velocity-loop force-direction authority. The new evidence only prevents prematurely treating angular-rate synchronization as a sufficient post-contact solution.

```text
S7 = FAIL
S8 = BLOCKED
S7 retry allowed = NO
```
