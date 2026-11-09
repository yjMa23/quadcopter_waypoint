# S7-Diagnosis-3 — Post-Contact Angular-Rate / Settle Causal Diagnosis

> Project: `/home/j/Isaac_RL_Projects/quadcopter_waypoint`
> Frozen on: 2026-08-30
> Starting commit: `d84daf2`
> Scope: diagnosis only. Historical gates remain frozen.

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
S7-Diagnosis = D4
S7-Diagnosis-2 = T2
S7 retry allowed = NO
```

## 1. Scientific question

With pre-contact velocity-attitude authority preserved so that the vehicle can physically reach the moving/rotating deck, determine whether the remaining safe-contact / settle failure is primarily caused by deck-relative angular-velocity mismatch at first contact, by inability of the existing post-contact attitude/rate pipeline to maintain angular synchronization, or by another contact/settle predicate.

The causal chain under test is:

```text
pre-contact velocity authority preserved
→ physical deck contact
→ safe-contact predicate decomposition
→ relative angular-rate counterfactual
→ contact retention
→ settle outcome
```

This round does not implement a deployable terminal controller. Any angular-velocity state matching is marked `DIAGNOSTIC ORACLE ONLY` and `NON-DEPLOYABLE`.

## 2. Frozen task and runtime

```text
TASK = Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0
seed = 145
num_envs = 1
device = cuda:0
no PPO
no checkpoint
no learned attitude action
no Direct-RL thrust/torque
```

Initial placement, moving/rotating deck trajectory, scripted 4-D high-level action, monotonic stage schedule, stage filter, velocity envelope, reference slew, contact-point compensation, PX4-like controller, contact physics, reward, success predicates, and all controller/contact parameters remain unchanged from S7-Diagnosis-2.

Before first physical deck contact, every case uses:

```text
q_controller_ref = q_velocity
```

The production blend is still computed and logged but is not injected pre-contact.

## 3. Frozen safe-contact predicate decomposition

The production safe-contact contract is decomposed without changing semantics:

```text
deck_contact
AND not_ground_contact
AND inside_effective_deck
AND precision_ok
AND not_hard_contact
AND normal_speed_ok
AND tangential_speed_ok
AND body_deck_angle_ok
AND relative_angular_speed_ok
AND upright_ok
AND penetration_ok
```

where `precision_ok` uses the frozen `landing_success_radius`, the speed/angle predicates use the frozen safe-contact thresholds, and `penetration_ok` uses the frozen `success_max_penetration`.

Production settle semantics also remain frozen:

```text
safe_contact true  → settle_hold_steps += 1
safe_contact false → settle_hold_steps = 0
successful settle  → settle_hold_steps >= cfg.settle_hold_steps
                     AND first_contact_precision_ok
```

## 4. Counterfactual cases

### A. `baseline_contact_triggered_alignment`

Formal reproduction of the previous Diagnosis-2 contact-triggered case:

```text
before first physical contact: q_controller_ref = q_velocity
after first physical contact:  q_controller_ref = existing production q_ref
```

No state injection.

The other cases are executed only if this baseline reproduces the established first-contact regime: physical contact near the deck center, low normal/tangential touchdown speed, relative angular speed near the prior ~2.04 rad/s evidence, `safe_contact=false`, and no settled landing.

### B. `one_shot_angular_velocity_match_oracle`

```text
DIAGNOSTIC ORACLE ONLY
NON-DEPLOYABLE
```

At the first real deck-contact physics substep, save the complete pre-intervention state/predicates and then exactly once apply:

```text
omega_robot_W := omega_deck_W
```

Robot position, attitude, linear velocity, stage/reference/action, production attitude reference, controller gains, and contact parameters remain unchanged. Post-contact attitude control uses the existing production reference. This isolates the first-contact relative-angular-rate initial condition.

### C. `held_angular_velocity_match_oracle`

```text
DIAGNOSTIC ORACLE ONLY
NON-DEPLOYABLE
```

The case is identical through first contact. After first contact, post-contact attitude control uses the existing production reference while the diagnostic runner maintains:

```text
omega_robot_W := omega_deck_W
```

at physics substeps while physical deck contact is retained. The intervention stops at successful settle, contact loss/crash, or exhaustion of the diagnostic window. The observation window covers at least the frozen `settle_hold_steps` duration. This is a strong causal oracle, not a candidate method.

## 5. Metrics and runtime artifacts

Each physics substep records stage/reference, translational state, `q_velocity`, production blend, controller reference, robot/deck attitude, body/deck angle, reference rate, world/deck/body-frame relative angular velocity, relative roll/pitch/yaw-rate components, all safe-contact predicates, contact/settle latches, contact force/impulse/penetration, controller tracking/saturation/body-rate/moment diagnostics, and finite-value checks. Policy-end rows additionally reflect the production `_get_dones()` settle update.

At first contact the runner explicitly outputs:

```text
first_contact_failed_predicates: [...]
```

For every case it also reports post-contact deck-contact fraction, safe-contact fraction, longest consecutive policy-step safe-contact sequence, and maximum settle-hold count. The summary keeps `contact exists`, `safe contact exists`, `safe contact exists briefly`, and `safe contact is sustained long enough to settle` distinct.

Runtime artifacts are written only below the ignored log tree:

```text
logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/
s7_post_contact_settle_diagnosis/

baseline_contact_triggered_alignment.json
one_shot_angular_velocity_match_oracle.json
held_angular_velocity_match_oracle.json
baseline_timeseries.csv
one_shot_angular_velocity_match_timeseries.csv
held_angular_velocity_match_timeseries.csv
safe_contact_predicate_summary.json
post_contact_angular_rate_settle_summary.json
```

## 6. Outcome taxonomy

### U1 — initial angular-rate mismatch dominates

If the baseline contacts but fails safe-contact/settle, while the one-shot match produces sustained safe contact and settled landing, the dominant second bottleneck is the first-contact relative-angular-rate initial condition. A later round may design deployable pre-contact angular-rate synchronization; this round stops at diagnosis.

### U2 — post-contact angular-rate maintenance dominates

If one-shot matching is followed by relative-angular-speed regrowth and settle failure, while held matching sustains safe contact and settles, the current post-contact attitude/rate pipeline cannot maintain angular synchronization with the rotating deck. A later round may design deployable angular-rate feedforward / authority allocation; this round does not.

### U3 — angular-rate mismatch is not sufficient explanation

If held matching effectively removes relative angular velocity but one or more non-angular safe-contact predicates remain violated during retained physical contact, relative angular rate is not the sole second bottleneck. The next round must diagnose the specific failing predicate rather than design an angular-rate controller.

### U4 — contact/settle physics dominates

If the held oracle removes angular mismatch and the non-angular kinematic safe-contact predicates are satisfied during contact, but physical contact cannot be retained or settle semantics cannot complete, contact retention / contact physics / settle pipeline dominates. No friction, restitution, threshold, or physics tuning is permitted here.

## 7. Forbidden changes

This diagnosis must not run PPO training, load checkpoints, retry S7, enter S8, tune rewards, controller gains, stage filtering/rates, velocity envelopes, safe-contact/success/contact thresholds, `settle_hold_steps`, mass/inertia, friction/restitution/PhysX, or modify the frozen historical tasks. It must not perform PX4 SITL, ROS2, HIL, or real-vehicle work.

In particular, the frozen `safe_contact_ang_vel = 1.50 rad/s` is an attribution threshold only. It must not be increased in response to the previously observed ~2.04 rad/s contact value.

## 8. Stop condition

1. Execute the baseline first. If its deterministic first-contact regime cannot reproduce the prior S7-Diagnosis-2 evidence within a reasonable deterministic tolerance, stop with reproducibility diagnosis and do not interpret Cases B/C.
2. Otherwise execute both angular-rate oracles, decompose the next failing safe-contact predicate, classify U1/U2/U3/U4, and synchronize only the new diagnosis result into the frozen S7 documents.
3. Regardless of outcome, retain:

```text
S7 = FAIL
S8 = BLOCKED
S7 retry allowed = NO
```

## 9. Executed result — 2026-08-30

The deterministic diagnosis executed on `cuda:0`, one environment, seed145, with no PPO, checkpoint, production task/controller change, reward/stage/threshold tuning, or physics tuning. Runtime artifacts are stored under the ignored directory:

```text
logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/
s7_post_contact_settle_diagnosis/
```

### 9.1 Baseline reproducibility and first-contact predicate attribution

`baseline_contact_triggered_alignment` exactly reproduced the Diagnosis-2 first-contact regime:

```text
first contact policy/substep         = 144 / 3
first contact XY                     = 0.034619 m
normal relative speed                = -0.047841 m/s
tangential relative speed            = 0.076914 m/s
robot angular velocity W             = [-0.030010, -2.027152, 0.002122] rad/s
deck angular velocity W              = [-0.005018,  0.017097,-0.000133] rad/s
relative angular velocity W          = [-0.024992, -2.044249, 0.002255] rad/s
relative angular speed               = 2.044403 rad/s
body/deck-normal angle               = 0.007267 rad
penetration                          = 0.019634 m
safe_contact                         = false
```

Crucially, the full frozen predicate decomposition at the first physical contact is:

```text
deck_contact                 = PASS
not_ground_contact            = PASS
inside_effective_deck         = PASS
precision_ok                  = PASS
not_hard_contact              = PASS
normal_speed_ok               = PASS
tangential_speed_ok           = PASS
body_deck_angle_ok            = PASS
relative_angular_speed_ok     = FAIL
upright_ok                    = PASS
penetration_ok                = PASS
```

Therefore the previously observed `2.0444 > 1.50 rad/s` was not merely one failure among several at first contact: **it was the only failed safe-contact predicate at that instant**.

The baseline later obtains brief safe contact but cannot sustain it:

```text
safe_contact ever                     = true
post-contact deck-contact fraction    = 0.254902
post-contact safe-contact fraction    = 0.169935
longest safe-contact sequence         = 1 policy step
maximum settle_hold_steps             = 1
settled                               = false
contact lost / regained               = true / true
deck miss                              = true
hard / ground / workspace crash       = false / false / false
controller saturation                 = all zero
NaN/Inf                               = false
```

### 9.2 One-shot angular-velocity match oracle

At exactly the same first physical contact, before intervention the relative angular speed was again `2.044403 rad/s` and `relative_angular_speed_ok` was the only failed predicate. The one-shot diagnostic state match:

```text
omega_robot_W := omega_deck_W
```

reduced the measured relative angular speed to exactly `0.0 rad/s` without changing pose, attitude, linear velocity, stage/reference/action, controller gains, or contact parameters. Immediately after the intervention every safe-contact predicate passed and `safe_contact=true`.

However the result did not settle:

```text
relative angular speed regrowth max   = 3.177802 rad/s
time to violate 1.50 rad/s again      = 0.77 s
safe_contact ever                     = true
post-contact deck-contact fraction    = 0.214765
post-contact safe-contact fraction    = 0.114094
longest safe-contact sequence         = 1 policy step
maximum settle_hold_steps             = 1
settled                               = false
contact lost / regained               = true / true
deck miss                              = true
hard / ground / workspace crash       = false / false / false
controller saturation                 = all zero
NaN/Inf                               = false
```

The one-shot intervention therefore proves that the high first-contact relative angular rate is causally sufficient to make the **first-contact safe-contact bit** false, but removing only that initial condition is not sufficient to produce sustained safe contact or settle.

### 9.3 Held angular-velocity match oracle

The strong held oracle also starts from the identical first-contact state. After intervention it keeps the vehicle/deck angular velocities matched while physical deck contact is retained. The intervention is effective:

```text
relative angular speed mean after intervention = 0.002643 rad/s
relative angular speed max after intervention  = 0.005286 rad/s
angular threshold violated again               = no
```

At the intervention instant, every safe-contact predicate passes. During retained contact there is no non-angular kinematic predicate failure. Nevertheless physical deck contact is lost before the frozen settle hold can complete:

```text
safe-contact failed predicates after angular-rate removal = [deck_contact]
safe_contact ever                                          = true
post-contact deck-contact fraction                         = 0.5
post-contact safe-contact fraction                         = 0.5
longest safe-contact sequence                              = 1 policy step
maximum settle_hold_steps                                  = 1
settled                                                    = false
contact retained                                           = false
contact lost                                               = true
deck miss / hard / ground / workspace crash               = false / false / false / false
controller saturation                                      = all zero
NaN/Inf                                                    = false
```

The held run intentionally stops at the diagnosis stop condition when contact is lost; it does not continue the oracle through flight/re-contact.

### 9.4 Causal diagnosis

```text
causal diagnosis = U4
```

Evidence chain:

```text
pre-contact velocity authority preserved
→ physical deck contact at XY ~= 3.46 cm
→ first-contact safe-contact decomposition shows only angular-rate predicate failing
→ one-shot omega match makes safe_contact immediately true
→ one-shot is not sustained and settle still fails
→ held omega match keeps relative angular speed ~= 0
→ all non-angular predicates pass while contact exists
→ physical contact is nevertheless lost before settle_hold_steps can complete
```

Therefore:

```text
is first-contact relative angular rate the dominant second bottleneck? = PARTIAL
```

It is a real causal blocker for the instantaneous first-contact safe-contact predicate, but it is **not** the dominant explanation for completion of the current settle pipeline because even the strong held oracle cannot retain physical contact long enough to settle.

Current decision:

```text
does current evidence justify deployable angular-rate/authority redesign? = NO
```

A deployable angular-rate synchronization mechanism may still be required later, but implementing it now would skip the newly exposed bottleneck. The next minimum experiment is diagnosis-only:

```text
contact retention / contact physics / settle-semantics causal diagnosis
```

It must determine why contact is lost immediately after an otherwise kinematically safe touchdown while keeping friction, restitution, mass/inertia, controller gains, stage/reference dynamics, contact thresholds, success thresholds, and `settle_hold_steps` frozen.

Frozen state remains:

```text
S7 = FAIL
S8 = BLOCKED
S7 retry allowed = NO
```

## S7-Diagnosis-4 follow-up — Contact retention / settle semantics

The U4 held-oracle state was reproduced again at `144/3`, `XY=0.034619 m`; post-intervention relative angular speed remained mean/max `0.002643/0.005286 rad/s`, but the first physical contact was lost at `145/0`, exactly the first physics substep after the next policy-boundary absolute Deck state write.

The Deck is configured as a kinematic rigid body. Its realized pose stayed at the previous absolute command through the four preceding 100 Hz substeps despite a nonzero root velocity, then the 25 Hz write advanced pose by `5.908 mm / 0.0006905 rad` in one operation (`3.963x / 3.875x` the motion expected over one 100 Hz substep). At that first post-write sample, current `force_matrix_w`, `net_forces_w`, and filtered force all became zero; contact returned one substep later at `0.024109 N`. The geometry proxy still reported `surface_clearance=-0.018777 m`, but its `0.035 m` landing offset is not a measured collider penetration and the actual collision prim BBox could not be resolved to a valid finite range, so V1 is not proven.

The longest physical and production-safe contact intervals after first contact were only `0.02 s`; shadow geometry-safe duration was `0.09 s`, below the frozen `0.12 s` settle interval. Therefore V4 is not the dominant mechanism.

Formal follow-up classification:

```text
S7-Diagnosis-4 = V2
most likely current bottleneck = 25 Hz absolute moving-deck pose rewrite / contact-manifold continuity
production contact/geometry semantics implicated = INCONCLUSIVE
moving-deck absolute-state update implicated = YES
angular-rate redesign next = NO
S7 retry allowed = NO
```

This does not revise the U4 finding that first-contact angular mismatch is causal. It establishes that removing that mismatch is insufficient while the moving kinematic Deck is advanced through policy-rate absolute pose rewrites that disrupt contact retention.
