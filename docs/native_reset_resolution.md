# Native kinematic reset resolution and full-horizon check

Date: 2026-11-10. Branch: `fix/physics-rate-deck-contact`. Starting commit: `10768db`.

## Current result

The **CPU native-twist reset blocker is fixed and runtime-verified**. Both 1-env and
16-env real tasks pass ten repeated full/subset reset cycles, seeded history-independent
observations/first held references, and 256 ordinary `env.step` calls with automatic resets.
This does not qualify the GPU motion backend or a learned landing policy.

A separate full-horizon replay also corrects an interpretation of the previous diagnosis:
its default protocol stopped eight physics samples after the first contact loss. That is
useful for contact-loss attribution, but `settled=false` in that truncated experiment does
not establish that the unchanged diagnostic controller can never settle later.
The historical default and all previous artifacts remain intact.

## Root cause and minimal fix

The installed CPU backend rejects linear/angular velocity setters for kinematic actors.
Writing a reset pose and a same-pose target alone leaves the prior solver interval's native
twist visible. The previous implementation detected this and stopped before a moving reset.

The installed `RigidBodyView.set_disable_simulations(data, indices)` provides an indexed
native reset mechanism. Raising PhysX `eDISABLE_SIMULATION` clears velocity, forces and the
old kinematic target. The fix temporarily disables **only the resetting deck bodies**,
restores their original activation flags, verifies native zero twist, then writes the new
pose and same-pose target. It executes after old terminal metrics have been latched.
The new target wakes the kinematic body; no global physics step is inserted.

References:
- https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physics.tensors/docs/api/python.html
- https://nvidia-omniverse.github.io/PhysX/physx/5.1.0/_build/physx/latest/struct_px_actor_flag.html

Implementation:
- `utils/deck_kinematic_motion.py`: indexed native reset, activation restoration and raw postcondition.
- `quadrotor_ship_landing_physical_deck_attitude_env.py`: invoke it only in the initialization/reset write.
- `quadrotor_ship_landing_physical_deck_env.py`: do not call the invalid kinematic velocity setter in corrected mode; preserve the sampled trajectory for the subclass.

This is not a runtime contact workaround: simulation is never disabled during a moving
physics substep. No raw state is replaced with command-cache zeros. Legacy mode defaults,
reward, controller, physics/contact parameters and success thresholds are unchanged.

## Runtime acceptance

Evidence directory: `benchmarks/native_reset_fix_20261110/`.
The pre-fix reproduction is retained at `logs/reset_native_fix/baseline_1env.json` and returned
`BLOCKED` at full reset with the previous native-twist error.

| Check | 1 environment | 16 environments |
| --- | --- | --- |
| Repeated full/subset reset cycles | 10 PASS | 10 PASS |
| Selected native twist immediately after reset | exactly zero | exactly zero |
| Subset order | `[0]` | `[15, 1]` |
| Unselected pose/twist/robot/clock/target/reference | vacuous for one env | other 14 rows bit-exact |
| Global simulation time advanced by reset | 0 | 0 |
| Same seed after different prior histories | observation and first reference bit-exact | observation and first reference bit-exact |
| First ordinary post-reset physics interval | target pose and interval twist match | target pose and interval twist match |
| Ordinary policy steps | 256 | 256 |
| Automatic resets observed | 5 | 18 |
| Finite observations/rewards | PASS | PASS |

The first auto-reset is deliberately triggered through the normal timeout buffer to exercise
`env.step`'s reset branch; subsequent terminations use unchanged task logic. Zero actions in
this test are a runtime stress check, **not a landing policy evaluation**.

Targeted boundary/qualification tests: **13 passed**. Legacy 16-env GPU smoke: **PASS**.
The latter only checks preservation of the old mode; it does not qualify corrected GPU motion.

Full suite: **231 passed, 21 subtests passed, 4 failed**. All four failures are unchanged
missing historical artifact inputs in `test_actor_preserving_checkpoint_migration.py`.
No tests were skipped, removed or rewritten to hide those missing inputs.
JUnit results are stored in the evidence directory.

## Full-horizon landing and follow-through

Command additions are explicit and preserve historical defaults:
- `--post-loss-physics-substeps 0`: run until the original task termination/horizon rather than truncating after contact loss.
- `--post-settle-policy-steps 25`: optionally observe one additional second after the first success event, with unchanged actuation.
- `--seed`: default remains 145.

All results below use CPU corrected motion, **oracle OFF**, no checkpoint and no training.
They retain the existing scripted high-level action and diagnostic velocity-attitude-before-contact
reference path. They are not a trained RL result or a PX4 deployment validation. No extra
motor shutdown, pose clamp, angular-velocity oracle or contact/success threshold change was added.

| Seed | First original settle event | Longest 100 Hz safe-contact interval | State after one-second follow-through |
| --- | ---: | ---: | --- |
| 145 | 5.44 s | 1.10 s | original settle flag remains true |
| 146 | 5.92 s | 1.12 s | original settle flag remains true |
| 147 | 4.60 s | 0.30 s | contact/settle not retained; stop reason `post_settle_contact_not_retained` |

All three runs pass the existing raw motion gate and reach the original success predicate at
least once. They also each contain an independently measured continuous safe-contact interval
longer than the frozen 0.12 s requirement. However, **only 145/146 retain success at the end of
the extra one-second observation**. Seed 147 is explicitly retained as a failed follow-through,
not erased by reporting only the first success. This small diagnostic set is not a success-rate
benchmark. No conclusion of universal stable landing or completed controller deployment is made.

The video `follow_through_145/corrected.mp4` shows the actual corrected CPU run through the
additional observation period. Encoding/decoding checks are separate from human visual review.
The previous 3.28 s old diagnostic video is not relabeled as this run.

## Historical assets located, but not transferred

All four original inputs exist on the original host under
`/home/j/Isaac_RL_Projects/quadcopter_waypoint/`. Their hashes were read directly there:

| Relative path | SHA-256 |
| --- | --- |
| `logs/imitation/behavior_cloning/bc_init_rlgames.pth` | `0669022b8b88af22a3ef3a3baebdd1d3c32c26ff0095ef9e2a2498b3e3aa7517` |
| `logs/imitation/behavior_cloning/best_bc.pth` | `44d49d53cabffd14e6e1a0f8639b422ae4f13881c9b5f24d36b801f4a9d93c67` |
| `logs/imitation/expert_dataset/manifest.json` | `25154bfa457bcc9848e51f63562d28e7ab25b5252188f0001d3ffc1578e83f49` |
| `logs/imitation/actor_preserving_ppo/bc_init_separate_formal_lambda50.pth` | `ff87150ad17c726494cd2dd6bb9d8666e3849658707cc921b68cc61eae111249` |

They have **not** been copied to the 5090 checkout. Therefore full-suite PASS is not claimed.
No substitute historical checkpoint or manifest was generated.

## Remaining boundaries

1. The previous mixed-motion GPU/readback contact gate remains failed; no GPU promotion or new GPU tuning was performed.
2. Continued actuation after terminal success does not maintain contact for every tested seed. A deployment-level touchdown/actuator handover remains unqualified; no controller redesign is bundled into this reset fix.
3. Historical-asset migration is still required for the four artifact-dependent tests on 5090.

CPU reset-qualified task development can proceed without the previous reset BLOCKED state.
PPO/S7 retry, S8, SITL, hardware actuation, dependency upgrades, merge and push were not executed.
