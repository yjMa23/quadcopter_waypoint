# Continuous-Stage PPO Sanity Contract (S7)

> Frozen before training on 2026-08-30. This document preregisters S7 only. S8 is explicitly out of scope.

## 1. Scientific question

S7 asks only whether the independent Continuous-Stage 22-D -> 4-D high-level landing-reference policy shows a finite, stable, physically interpretable PPO learning signal after the S0-S6 mathematical/reference/controller chain has passed.

S7 PASS does **not** mean final thesis-level landing performance and does not impose a settled-landing >=95% target. That belongs to later candidate gates.

## 2. Frozen experiment identity

- task_id: `Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0`
- seed: `42`
- device: `cuda:0`
- num_envs: `64`
- max_epochs: `30`
- training: `scratch PPO`
- checkpoint loading: disabled
- actor-preserving initialization: forbidden
- PPO production config remains unchanged; S7 uses the supported `--max_iterations 30` CLI override.

The policy action remains `[a_t1, a_t2, a_n, a_stage]`: 3-D deck-relative velocity plus continuous landing stage. RL does not learn `omega x r`, terminal attitude, yaw, thrust, torque, body-rate, allocation, or motor commands.

## 3. Frozen checkpoint/evaluation schedule

Formal checkpoints are fixed before training:

- epoch `0`: exact pre-update network saved by the training process after agent construction and before PPO updates
- epoch `10`
- epoch `20`
- epoch `30`

The formal deterministic evaluation protocol is identical for all four checkpoints:

- evaluation seed: `145`
- evaluation episodes: `256`
- evaluation num_envs: `64`
- device: `cuda:0`
- same task, physics, success definition, evaluator implementation, and episode count
- deterministic player action selection

The 256-episode protocol and seed145 are frozen from the project's established formal M2 evaluation convention; they are not selected after seeing S7 results.

## 4. Frozen PPO configuration

The existing Continuous-Stage PPO config is reused without performance tuning. In particular the following remain frozen unless a real shape/runtime incompatibility prevents execution:

- network: `[64, 64]`, ELU
- learning_rate: `1e-4`
- gamma: `0.99`
- tau: `0.95`
- horizon_length: `24`
- minibatch_size: `384`
- mini_epochs: `5`
- e_clip: `0.2`
- entropy_coef: `0.0`
- normalize_input/value: enabled
- save_frequency: `10`

The production config retains `max_epochs: 200`; S7 overrides only runtime length to 30 iterations through the existing CLI.

## 5. Required evaluation evidence

Landing/failure:

- settled landing / landing success
- timeout
- deck miss
- hard contact
- ground crash

Terminal/contact kinematics where latched reliably:

- terminal/touchdown XY error
- normal relative speed
- tangential relative speed
- relative angular speed
- body-deck attitude metric
- contact impulse

Continuous-stage:

- stage mean/std/min/max
- stage variation
- stage saturation ratio
- stage action mean/std/abs-max

Reference/controller:

- reference saturation ratio
- velocity tracking error
- terminal alpha
- terminal attitude conflict
- terminal attitude tilt saturation
- attitude reference rate
- controller acceleration/tilt/thrust/body-rate/moment saturation
- NaN/Inf or numerical anomalies

The evaluator must not reinterpret observation index 15 as historical `align_success`; for this task index 15 is the previous filtered landing stage. If the inherited Fixed-Stage align latch exists, it may only be exposed as `legacy_align_success`, never as the Continuous-Stage decision state.

## 6. PASS gate

S7 PASS requires all of the following:

1. Numerical: training and evaluation remain finite, without NaN/Inf, value/loss explosion, or controller numerical explosion.
2. Policy behavior: stage does not remain pathologically locked at 0 or 1, stage variation is finite, and there is no obvious high-frequency stage chattering; references/controller are not persistently saturated.
3. Physical learning signal: epoch0 -> epoch10 -> epoch20 -> epoch30 shows a clear, interpretable improvement in normalized/training return together with at least some landing-related physical metrics. Metrics need not be strictly monotone.
4. Reward-only improvement is insufficient: if return improves while all physical landing metrics fail to improve, S7 fails.
5. Safety: no learned ground-crash shortcut, persistent hard-contact strategy, or controller-saturation-dominated policy.

No post-hoc `success > X` or `return > X` threshold may be introduced.

## 7. Failure taxonomy

If S7 fails, classify the dominant evidence as one or more of:

A. no learning signal
B. stage collapse near 0 or 1
C. stage chattering
D. reference saturation
E. controller tracking failure
F. timeout dominated
G. approach improves but touchdown fails
H. contact/post-contact drift
I. critic/value instability
J. reward improves but physical metrics do not

On FAIL: preserve logs/checkpoints/evaluations/diagnostics, write the conclusion, and `STOP AT S7`.

## 8. Forbidden tuning/scope during S7

The following are explicitly forbidden:

- 256-env training
- 100-200 epoch candidate training
- multi-seed candidate search
- PX4 SITL
- ROS2
- HIL
- real vehicle
- reward redesign
- reward coefficient tuning
- controller gain tuning
- success threshold tuning
- stage-rate tuning
- terminal-attitude limit tuning
- contact threshold tuning
- loading Fixed-Stage M2 or Direct-RL checkpoints
- actor-preserving initialization

S8 must not be executed in this run.

## 9. Runtime artifact contract

Formal S7 runtime evidence is stored below a dedicated S7 directory under the existing ignored RL logs tree, including:

- training console log / TensorBoard event data
- exact epoch0 checkpoint
- epoch10/20/30 checkpoints
- SHA-256 hashes
- epoch0/10/20/30 per-episode CSV and summary JSON
- final S7 summary/conclusion

Ignored runtime logs are not force-added to git. Formal conclusion and any necessary evaluator/test changes are committed.

## 10. Executed S7 result — 2026-08-30

S7 was executed exactly once with the frozen contract:

```text
training task   = Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0
num_envs        = 64
training seed   = 42
device          = cuda:0
training        = scratch PPO
max iterations  = 30
evaluation seed = 145
eval episodes   = 256 per checkpoint
checkpoints     = epoch0 / epoch10 / epoch20 / epoch30
```

The training process saved the exact pre-update actor before PPO updates. RL-Games appends `.pth`, so the runtime file is `s7_seed42/epoch0.pth.pth`; this is the exact epoch-0 evidence, not a separately initialized evaluator actor.

### 10.1 Checkpoint hashes

```text
epoch0  3ea8eee80ba45ccbdb0e36e9d8ba845b00be4cf0b88bd0517e1048ac6ef3e75a
epoch10 6a61397373de7c02f7433b2b61b02f928ed833c448ee0a0c93695dd1697a9949
epoch20 00eb5bb206296ddb46771c252057a56389df758a60760f9ce73ef60075882461
epoch30 0080d34d404016cc7c50bd4f9ada48227aa434a3b301fece04b5e28c7f0d021b
```

### 10.2 Deterministic evaluation

All four evaluations reported `all_finite_episode_metrics=true`.

| metric | epoch0 | epoch10 | epoch20 | epoch30 |
|---|---:|---:|---:|---:|
| normalized return mean | -0.2689 | -0.6332 | -0.3014 | -0.1987 |
| settled landing | 0.00% | 0.00% | 0.00% | 0.00% |
| timeout | 87.50% | 37.50% | 85.94% | 95.31% |
| total crash | 12.50% | 63.28% | 14.06% | 5.08% |
| deck miss | 0.00% | 0.00% | 0.00% | 0.00% |
| hard contact | 0.00% | 0.00% | 0.00% | 0.00% |
| ground crash | 0.00% | 0.00% | 0.00% | 0.00% |
| terminal XY error mean [m] | 0.6149 | 1.8399 | 0.7884 | 0.4550 |
| abs normal relative speed mean [m/s] | 0.0484 | 0.0776 | 0.0532 | 0.0578 |
| tangential relative speed mean [m/s] | 0.0448 | 0.3016 | 0.0718 | 0.0590 |
| terminal relative angular speed mean [rad/s] | 0.0316 | 0.0325 | 0.0334 | 0.0340 |
| stage mean | 0.4747 | 0.4800 | 0.4275 | 0.4212 |
| stage std | 0.0449 | 0.0636 | 0.0749 | 0.0638 |
| stage variation | 0.5052 | 0.7410 | 1.2895 | 1.0061 |
| stage saturation ratio | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| reference saturation ratio | 0.0000 | 0.0051 | 0.0060 | 0.0069 |
| velocity tracking error mean [m/s] | 0.0562 | 0.0686 | 0.0675 | 0.0637 |
| controller saturation aggregate | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| terminal alpha mean | 0.0124 | 0.0058 | 0.0061 | 0.0036 |

No formal checkpoint produced deck contact or settled landing. The generic crash term is therefore not hard-contact/deck-miss/ground-crash dominated; the physical sub-latches above remain zero, so those terminations are workspace-type crashes inherited from the task failure taxonomy.

### 10.3 Training stability

TensorBoard training diagnostics are finite throughout:

```text
actor loss       first 0.07843, last -0.00394, range [-0.01992, 0.07843]
critic loss      first 0.48306, last 0.06514, range [0.00815, 0.57577]
KL               first 0.04236, last 0.01886, range [0.01314, 0.05970]
bounds loss      max 6.53e-05
controller sat   0 in formal deterministic evaluations
```

Therefore S7 is not rejected for NaN/Inf, critic explosion, or controller saturation.

### 10.4 Gate decision

```text
S7 = FAIL
learning signal = FAIL
stage behavior  = finite, non-saturated, but terminal commitment insufficient
controller      = stable
STOP AT S7
S8 = NOT EXECUTED
```

There is a limited epoch30 improvement versus epoch0 in normalized return, terminal XY error, and total crash rate. However this is not a clear/stable epoch0 -> 10 -> 20 -> 30 learning trend: epoch10 is strongly worse, epoch20 remains near/below baseline in return, every checkpoint has zero contact/settle, and epoch30 is 95.31% timeout dominated. Reward/approach improvement at the final checkpoint is therefore insufficient to PASS the preregistered physical-learning gate.

### 10.5 Failure taxonomy and most likely root cause

Dominant classification:

```text
A. no clear/stable learning signal
F. timeout dominated
G. approach improves but touchdown fails
```

Not supported by evidence:

```text
B. hard 0/1 stage collapse        = no
C. pathological stage chattering = no clear evidence
D. persistent reference saturation = no (<=0.69% mean)
E. controller tracking failure   = no explosion; tracking remains finite
I. critic/value instability      = no
```

The strongest root-cause hypothesis is **insufficient learned terminal commitment**. At epoch30 the policy improves horizontal approach (`terminal XY mean 0.455 m`) but stage remains centered near `0.421` with mean per-episode stage maxima only about `0.525`, while terminal attitude blending is barely activated (`terminal alpha mean 0.0036`). The policy therefore does not reliably enter the terminal descent/contact regime, so the landing bonus/contact metrics stay identically zero and the episode ends by timeout.

This is a diagnosis hypothesis, not a post-hoc reward/controller tuning decision.

### 10.6 Minimum next diagnosis before any S7 retry

Do not train longer and do not enter S8. The next round should be diagnosis-only:

1. Reuse the frozen epoch0/10/20/30 CSV/TensorBoard evidence to stratify return, clearance, XY error, normal reference, and reward components by stage band; confirm whether PPO receives a useful gradient for progressing from mid-stage to terminal stage.
2. Run a no-learning scripted monotonic-stage counterfactual on the same S7 task/reset distribution and seed145, using the existing reference/controller chain. This tests whether forcing stage toward 1 unlocks contact/settle under the current physical envelope without changing reward or controller parameters.
3. Compare scripted-vs-policy terminal alpha, desired height/clearance, normal relative reference, and timeout causes. If the scripted schedule reaches contact while PPO does not, isolate policy/reward attribution; if it also fails, diagnose task-distribution/reference-envelope reachability first.
4. Only after that evidence, preregister the smallest justified S7 retry change. Do not alter reward coefficients, controller gains, success thresholds, stage-rate limits, or train for 100/200 epochs during diagnosis.

### 10.7 Executed S7-Diagnosis — 2026-08-30

The diagnosis was executed without new training and without modifying the production task, reward, controller gains, stage filter/rate limits, terminal attitude limits, or success/contact thresholds. Runtime artifacts are stored under the ignored directory:

```text
logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/s7_diagnosis/
```

The offline attribution used the already-saved epoch0/10/20/30 episode CSV and evaluation JSON files. Episode-level filtered-stage maxima never reached the terminal bands:

```text
                     epoch0    epoch10   epoch20   epoch30
stage mean           0.4747    0.4800    0.4275    0.4212
stage max mean       0.4905    0.5506    0.5433    0.5252
stage max global     0.5199    0.6872    0.6508    0.6620
stage variation      0.5052    0.7410    1.2895    1.0061
fraction max >=0.75  0         0         0         0
fraction max >=0.90  0         0         0         0
```

For epoch30, the per-episode CSV gives a global `|a_stage|` maximum of `0.6765`. Because production `normalized_stage_action` maps `[-1, 1] -> [0, 1]`, this bounds the largest possible raw normalized stage in the saved rollout by `0.8382`; the observed filtered-stage global maximum is only `0.6620`. Therefore the saved actor did not issue a command capable of establishing a sustained >=0.90 terminal commitment. This supports a policy-side commitment deficit, but it does **not** by itself prove that the deterministic terminal pipeline is viable.

The deterministic counterfactual then exercised the production 4-D action interface on the default moving/rotating deck with seed145. It did not load a checkpoint and did not write `_landing_stage` directly.

Low-stage control behaved as intended:

```text
filtered stage max             = 0.0000
terminal alpha max             = 0.0000
terminal XY error              = 0.0050 m
contact                        = false
settled landing                = false
timeout                        = true
reference saturation           = 0
controller saturation          = 0 on all internal limits
NaN/Inf                        = false
```

The monotonic-stage counterfactual proved that the stage filter itself can enter the terminal region:

```text
raw stage max                  = 1.0000
filtered stage max             = 1.0000
time filtered stage >=0.75     = 65.19%
time filtered stage >=0.90     = 61.48%
terminal alpha max             = 1.0000
terminal tilt saturation       = 0
controller saturation          = 0 on all internal limits
NaN/Inf                        = false
```

However, the terminal/contact pipeline did not complete touchdown. Before terminal blending (`alpha < 0.5`), mean velocity-tracking error was only `0.0364 m/s`. Once terminal blending was almost fully active (`alpha >= 0.95`), mean tracking error increased to `0.6356 m/s`; the peak reached `1.2241 m/s`, which is `14.8x` the low-stage peak baseline. Horizontal error stayed near millimeters through the early commitment ramp, then diverged after terminal alpha approached 1.0 and reached `1.9265 m`, ending in a workspace crash without contact. At the same time, the velocity-attitude-vs-deck attitude conflict grew to `0.2813 rad` (`16.12 deg`) while all PX4-like internal saturation flags remained zero.

The production source explains the observed coupling: terminal guidance computes

```text
q_blend = slerp(q_velocity_attitude, q_deck, terminal_alpha)
```

and at `terminal_alpha -> 1` the commanded attitude converges to the deck attitude. The deterministic evidence therefore indicates that full deck-attitude commitment can remove the attitude authority needed by the velocity loop to maintain the moving contact-point velocity reference. The failure is not caused by an inability of the stage filter to reach terminal stage, and it is not yet justified to attribute S7 primarily to PPO exploration/credit assignment.

Formal diagnosis outcome:

```text
S7 = FAIL
S8 = BLOCKED
root-cause classification = D4
S7 retry allowed          = NO
```

Most likely root cause:

> **Terminal attitude guidance/reference interface conflict:** full deck-attitude blending under terminal commitment conflicts with the velocity-derived attitude needed to track the moving/rotating deck contact-point reference, causing a large tracking-error/XY divergence without controller saturation.

The next minimum experiment must remain diagnosis-only and isolate this interface. It should compare the frozen production full-blend path against diagnostic attitude-reference compositions that preserve deck-normal/yaw alignment while retaining the lateral acceleration authority required by the velocity loop. This next experiment must not tune controller gains, reward coefficients, stage dynamics, success thresholds, or train a policy. Only after a deterministic terminal-reference composition can achieve stable contact/settle may an S7 retry be preregistered.

### 10.8 Executed S7-Diagnosis-2 — Terminal Force / Attitude Authority

The follow-up deterministic counterfactual was executed on the same Continuous-Stage task with `1 env / cuda:0 / seed145`, no policy checkpoint, no learning, and no production task/controller/reward/stage/threshold changes. Full runtime evidence is recorded in `docs/terminal_force_attitude_authority_diagnosis.md`; ignored runtime artifacts are under `logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/s7_terminal_authority_diagnosis/`.

`production_full_blend` reproduced D4: terminal alpha reached `1.0`, force-direction conflict reached `0.2833 rad`, mean/max specific-force mismatch reached `0.9613 / 2.7692 m/s^2`, terminal tracking mean reached `0.6390 m/s`, peak tracking error reached `1.2275 m/s`, XY diverged to `1.9265 m`, and the episode ended in workspace crash without contact. All controller saturation ratios remained zero and all diagnostics were finite.

`velocity_attitude_only` changed only the attitude reference passed to the controller. The actual force-direction conflict fell to a `0.0103 rad` maximum, mean force mismatch fell to `0.00588 m/s^2`, terminal tracking mean fell to `0.1161 m/s`, tracking peak fell to `0.3076 m/s`, and physical deck contact occurred at `0.0346 m` XY error. This establishes the causal link from the pre-contact terminal attitude override to the D4 force-vector/tracking divergence under the current training surrogate.

The `contact_triggered_alignment_oracle` retained velocity attitude until first simulator deck contact and then enabled the existing production terminal attitude reference. It also reached the same first contact, but did not settle and later produced a deck miss. At first contact, normal/tangential relative speeds were only `-0.0478 / 0.0769 m/s` and body/deck-normal angle was `0.00727 rad`, while relative angular speed was `2.0444 rad/s`; `safe_contact=false`. The present evidence therefore indicates a second post-contact attitude/angular-rate/settle bottleneck rather than a completed landing solution.

Formal result:

```text
S7 = FAIL
S8 = BLOCKED
S7-Diagnosis-2 = T2
S7 retry allowed = NO
```

The pre-contact terminal interface now has causal evidence that it must preserve velocity-loop force-direction authority, but the final deployable authority allocator is not implemented here. The next minimum experiment remains diagnosis-only: isolate post-contact attitude/angular-rate/contact-retention failure without tuning frozen gains, rewards, stage dynamics, contact thresholds, or success thresholds.

### 10.9 Executed S7-Diagnosis-3 — Post-contact angular-rate / settle

The follow-up diagnosis reproduced the same first contact at `XY=0.034619 m`. Full safe-contact decomposition showed that `relative_angular_speed_ok` was the **only** failed predicate at first contact: relative angular speed was `2.044403 rad/s`, while all translation, attitude, deck-inside, upright, hard-contact, and penetration predicates passed.

The one-shot diagnostic oracle set `omega_robot_W := omega_deck_W` once at first contact. Relative angular speed became `0.0 rad/s` and `safe_contact` immediately became true, proving that the first-contact angular-rate mismatch directly causes the initial safe-contact failure. However, only one settle step was accumulated; relative angular speed later regrew to `3.177802 rad/s`, contact was lost/regained, and the run ended in deck miss.

The held oracle kept relative angular speed at mean/max `0.002643/0.005286 rad/s`. While contact was retained, no non-angular safe-contact predicate failed, but physical contact was lost before `settle_hold_steps` could complete. Therefore the formal diagnosis is:

```text
S7 = FAIL
S8 = BLOCKED
S7-Diagnosis-3 = U4
S7 retry allowed = NO
```

The current dominant second bottleneck is **contact retention / contact physics / settle semantics**. First-contact angular-rate mismatch is causal but only partial; current evidence does not justify implementing a deployable angular-rate/authority redesign before the contact-retention mechanism is isolated. Next remains diagnosis-only with physics and thresholds frozen.
