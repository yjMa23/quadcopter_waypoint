# S7-Diagnosis-4 — Contact Retention / Sensor-Geometry / Settle-Semantics Causal Diagnosis

> Project: `/home/j/Isaac_RL_Projects/quadcopter_waypoint`
> Frozen on: 2026-08-30
> Starting commit: `763fdb0`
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
S7-Diagnosis   = D4
S7-Diagnosis-2 = T2
S7-Diagnosis-3 = U4
S7 retry allowed = NO
```

## 1. Scientific question

With the inherited held angular-rate oracle eliminating deck-relative angular mismatch after the first physical touchdown, determine why the production `deck_contact` bit disappears before the frozen settle hold can complete.

This round distinguishes four layers without tuning any of them:

```text
physical rigid-body separation
vs
landing geometry proxy / collider / ContactSensor contract mismatch
vs
policy-boundary absolute moving-deck state rewrite discontinuity
vs
25 Hz settle bookkeeping temporal aliasing of 100 Hz contact
```

The causal chain under test is:

```text
pre-contact velocity authority preserved
→ physical contact
→ held angular synchronization
→ safe-contact predicates satisfied
→ contact retention attribution
→ settle semantics attribution
```

This round does not make the vehicle land successfully, tune PhysX, retry S7, or design a deployable terminal controller.

## 2. Frozen task and runtime

```text
TASK = Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0
seed = 145
num_envs = 1
device = cuda:0
no PPO
no checkpoint
```

The scripted 4-D high-level action, initial placement, moving/rotating deck, pre-contact `q_velocity` authority rule, existing stage/reference/controller path, contact parameters, reward, success semantics, and held angular-rate oracle are inherited from S7-Diagnosis-3.

Before first physical contact:

```text
q_controller_ref = q_velocity
```

After contact, the inherited strong counterfactual keeps:

```text
omega_robot_W := omega_deck_W
```

while physical deck contact remains available.

```text
DIAGNOSTIC ORACLE ONLY
NON-DEPLOYABLE
```

## 3. Frozen contact-sensor contract

Production contact remains defined by the existing physical-deck environment:

```text
ContactSensor prim = /World/envs/env_.*/Deck
filter_prim_paths_expr = /World/envs/env_.*/Robot/body
history_length = 3
update_period = 0.0

filtered_contact_force = max(norm(force_matrix_w))
deck_contact = filtered_contact_force > contact_force_threshold
contact_force_threshold = frozen production value
```

The runner may inspect ContactSensorData fields such as `force_matrix_w`, `force_matrix_w_history`, `net_forces_w`, `net_forces_w_history`, `contact_pos_w`, `friction_forces_w`, `current_contact_time`, and `last_contact_time` when present. Missing or disabled data must be reported as `unavailable`. The sensor configuration and physics semantics are not changed to obtain diagnostics.

## 4. Frozen landing-geometry proxy contract

The attitude-aware physical task defines a kinematic landing proxy:

```text
robot_bottom_point_w = robot_root - robot_landing_surface_offset * robot_body_z_w
robot_landing_surface_offset = 0.035 m
surface_clearance = signed distance from this proxy point to the analytic deck top surface
penetration_proxy = max(-surface_clearance, 0)
```

This proxy is not declared to be the actual PhysX collider penetration. The diagnosis must preserve the distinction:

```text
proxy_contact = penetration_proxy > 0
proxy_contact != physical contact
```

The runner also records the actual ContactSensor filtered prim contract and inspects the Crazyflie collision/contact prim relationship without modifying USD/collider data.

## 5. Frozen moving-deck update contract

Current policy-boundary chronology is:

```text
25 Hz policy boundary
→ _pre_physics_step()
→ _update_pad_motion()
→ _write_absolute_deck_state()
→ deck.write_root_pose_to_sim(...)
→ deck.write_root_velocity_to_sim(...)
→ 4 × 100 Hz physics substeps
```

At each boundary the diagnosis records realized deck pose/velocity before `_pre_physics_step`, the previous prescribed command, command-vs-realized errors, the realized/commanded state immediately after the absolute write, and the first following physics substep. This is attribution only; the default Case A does not alter the update semantics.

## 6. Frozen settle bookkeeping contract

Production settle semantics remain:

```text
safe_contact sampled by _get_dones() at 25 Hz
safe_contact true  → settle_hold_steps += 1
safe_contact false → settle_hold_steps = 0
successful settle  → settle_hold_steps >= cfg.settle_hold_steps
                     AND first_contact_precision_ok
```

Frozen values:

```text
settle_hold_steps = 3
policy dt = 0.04 s
physics dt = 0.01 s
```

The runner additionally computes physics-rate shadow counters, marked:

```text
DIAGNOSTIC ONLY
DOES NOT CHANGE PRODUCTION SUCCESS
```

No shadow result may write `task._landing_success`, `task._successful_settle`, or `task._settle_hold_steps`.

## 7. Case A — held angular-rate U4 reproduction

The runner first reproduces `held_angular_velocity_match_oracle` from S7-Diagnosis-3. Required deterministic regime:

```text
first contact policy/substep ~= 144 / 3
first contact XY ~= 0.0346 m
first-contact relative angular speed ~= 2.0444 rad/s
post-oracle relative angular speed approximately zero
safe_contact true at least once
maximum settle_hold_steps = 1
physical contact subsequently lost
```

If this cannot be reproduced within the frozen deterministic tolerance, execution stops with a reproducibility diagnosis and no causal V1–V4 interpretation.

## 8. Physics-substep instrumentation

The retained time-series includes at least eight physics substeps before first contact and at least eight after first contact loss unless production termination occurs earlier. Every relevant physics substep records:

- policy/substep/physics index and policy-boundary chronology;
- robot root position, attitude, linear/angular velocity;
- deck realized pose/velocity and prescribed command;
- command-vs-realized position/orientation/linear/angular-velocity errors;
- post-write pose/velocity jump at policy boundary;
- `deck_contact`, filtered contact force, raw ContactSensor diagnostics and availability;
- robot bottom proxy point, deck normal, surface point, bottom point in deck frame;
- `surface_clearance`, `penetration_proxy`, finite-difference clearance rate, normal/tangential relative speed;
- `clearance_rate_consistency_error = abs(clearance_rate_fd - normal_relative_speed)` where the timing convention permits a direct comparison;
- relative angular speed and all frozen safe-contact predicates;
- production settle count plus diagnostic physics-rate physical/proxy/safe-contact counters.

The report explicitly answers whether the first contact loss occurs at the first physics substep after a policy-boundary absolute deck-state rewrite.

## 9. Shadow contact and temporal attribution

The diagnosis computes:

```text
physical_contact = production ContactSensor deck_contact
proxy_contact = penetration_proxy > 0
```

A `shadow_safe_contact` retains all production safe-contact predicates but substitutes only `proxy_contact` for the production `deck_contact` bit. It is used only to answer whether the kinematic state would have remained settle-compatible if the ContactSensor contact bit were ignored.

It also reports:

```text
physical contact duration and longest 100 Hz sequence
100 Hz production-safe-contact duration and longest sequence
proxy-contact duration and longest sequence
shadow geometry-safe duration and longest sequence
policy boundaries crossed while physical contact remains valid
whether an equivalent 3-policy-sample settle interval exists at physics rate
```

No thresholds are retuned.

## 10. Optional Case B — no absolute deck rewrite attribution oracle

Only after Case A reproduction passes, the runner may attempt a short post-contact counterfactual:

```text
DIAGNOSTIC ORACLE ONLY
NON-DEPLOYABLE
```

Before first safe contact it is identical to Case A. During a short post-contact window it may monkeypatch the runner/environment call path so the already velocity-driven deck is not additionally teleported to an analytical absolute pose at each policy boundary, while preserving the deck velocity state and recording analytical-trajectory deviation.

If this cannot be isolated cleanly from production semantics, Case B is skipped and marked `INCONCLUSIVE`; production source must not be restructured merely to run the counterfactual.

## 11. Outcome taxonomy

### V1 — contact sensor / geometry contract mismatch

Use V1 when physical `deck_contact` disappears while the frozen kinematic proxy remains in the contact region and is closing/non-separating, with raw/filter/contact diagnostics supporting a sensor/contact-geometry mismatch.

### V2 — deck absolute-state rewrite dominates

Use V2 when contact loss is repeatedly aligned to the first physics substep after policy-boundary absolute deck-state writes and a measurable state discontinuity or clean no-rewrite counterfactual changes retention.

### V3 — real post-contact physical separation dominates

Use V3 when sensor contact loss is accompanied by genuine kinematic separation and clearance evolution is consistent with relative normal motion.

### V4 — settle temporal sampling semantics dominates

Use V4 when 100 Hz physical/safe contact persists for the equivalent frozen settle duration but 25 Hz `_get_dones()` bookkeeping fails to accumulate the three required samples.

If evidence does not uniquely satisfy a taxonomy gate, report the closest supported class and explicitly mark unresolved sub-attributions rather than inventing certainty.

## 12. Forbidden changes

This diagnosis must not run PPO training, load checkpoints, retry S7, enter S8, tune rewards, controller gains, stage filters/rates, velocity envelopes, safe-contact/contact-force/success/hard-contact thresholds, `settle_hold_steps`, mass/inertia, friction/restitution, contact/rest offsets, PhysX solver settings, or modify frozen historical task/controller source.

In particular it must not add friction/damping, change restitution, weaken contact thresholds, reduce settle hold, alter collider/USD geometry, or replace production `safe_contact` with shadow contact.

## 13. Runtime artifacts

Runtime artifacts are written only under the ignored directory:

```text
logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/
s7_contact_retention_diagnosis/

held_angular_contact_retention.json
held_angular_contact_retention_timeseries.csv
policy_boundary_deck_update.json
contact_sensor_geometry_summary.json
settle_temporal_attribution.json
contact_retention_diagnosis_summary.json
```

If Case B is cleanly available, also write:

```text
no_absolute_deck_rewrite_oracle.json
no_absolute_deck_rewrite_timeseries.csv
```

## 14. Stop condition

1. Reproduce U4 Case A first. If it fails, stop at reproducibility diagnosis.
2. Otherwise establish or falsify the contact-retention causal layer and classify V1/V2/V3/V4 from frozen evidence.
3. Do not repair the implicated layer in this round.
4. Regardless of outcome retain:

```text
S7 = FAIL
S8 = BLOCKED
S7 retry allowed = NO
```

## 15. Executed result — 2026-08-30

Case A reproduced the frozen U4 contact state exactly: first physical contact occurred at policy/substep `144/3`, `XY=0.034619 m`, with pre-oracle relative angular speed `2.044403 rad/s`; `relative_angular_speed_ok` was again the only failed predicate. The held oracle reduced relative angular speed to `0` at intervention and retained mean/max `0.002643/0.005286 rad/s` through the initial contact-loss transition, making `safe_contact=true` at first touchdown. Production still reached only `settle_hold_steps=1` and did not settle.

The first physical-contact loss occurred at `145/0`, exactly the first 100 Hz physics substep after the next policy-boundary `_update_pad_motion() -> _write_absolute_deck_state()` call. Immediately before that boundary, production still reported `deck_contact=true` and `safe_contact=true`. The Deck is a kinematic rigid body. Its realized pose remained exactly equal to the previous absolute command through the four preceding physics substeps despite a nonzero reported root velocity; the next 25 Hz absolute write then advanced the Deck by `5.908 mm` and `0.0006905 rad` at once. Those jumps are `3.963x` and `3.875x` the translation/rotation expected from one 100 Hz continuous-motion substep. The jump contains a `-1.855 mm` deck-normal component.

At contact loss, both the current filtered force and current raw `force_matrix_w`/`net_forces_w` norm became exactly `0 N`; their histories still contained the previous contact impulse, and physical contact returned one physics substep later with current raw/filtered force `0.024109 N`. Therefore the first loss is not caused by the production filter discarding a simultaneously nonzero raw current force: the current reported contact pair/manifold itself disappears transiently at the rewrite boundary.

The analytic landing proxy remains in its contact region at the loss sample: `surface_clearance=-0.018777 m`, `penetration_proxy=0.018777 m`, and normal relative speed is `-0.055883 m/s`. The cross-policy finite-difference clearance rate is not interpreted as a direct kinematic consistency test because it includes the absolute Deck rewrite. The actual Crazyflie collision prim is `/World/envs/env_0/Robot/body/body_collision/geometry`, while the ContactSensor filter targets `/World/envs/env_.*/Robot/body`; however the loaded USD collision prim does not expose a valid finite bounding range through the diagnostic BBox query. Consequently this round does **not** infer a real collider-bottom offset from the `0.035 m` analytic proxy, and V1 remains secondary/inconclusive rather than proven.

Temporal attribution also rejects V4 as the dominant explanation. From first contact onward, the longest physical-contact sequence and longest production-safe-contact sequence are both only `2` physics steps (`0.02 s`), versus the frozen equivalent settle interval of `12` physics steps (`0.12 s`). Geometry-shadow safe contact lasts `9` physics steps (`0.09 s`), still below the required interval. Thus the policy-rate settle counter cannot be blamed for missing a physically sustained 0.12 s contact interval.

Case B was intentionally not executed. Because the Deck is kinematic and does not continuously integrate its pose from the reported root velocity in this path, simply suppressing the next absolute pose write would freeze the Deck rather than create the intended continuously moving counterfactual; maintaining a separate analytical command would also alter the reference-adapter semantics. Production source was therefore not restructured for a diagnosis-only oracle.

Formal classification:

```text
S7-Diagnosis-4 = V2
most likely bottleneck = 25 Hz absolute moving-deck pose rewrite / contact-manifold continuity
production contact/geometry semantics implicated = INCONCLUSIVE
moving-deck absolute-state update implicated = YES
settle temporal sampling dominant = NO
angular-rate redesign next = NO
S7 retry allowed = NO
```

The next minimum step is to preregister a physically consistent moving-deck update semantics diagnosis/design that preserves continuous contact-manifold motion at the 100 Hz physics rate while leaving reward, controller, reference, thresholds, contact material, and PhysX tuning frozen. This round stops before implementing that correction.
