# Physics-rate task integration implementation plan — 2026-11-10

Goal: select a measured moving-deck backend and integrate opt-in physics-step
kinematic targets into the existing drone task, with same-backend legacy/new data.
Spec: this session's user instructions and `RL_PROJECT_FINAL_RESEARCH_TARGET.md`.
Architecture: preserve legacy defaults; extend only deck dispatch/state sampling in
the attitude task and reference sampling in the continuous-stage task. Initialization
writes establish state; runtime targets advance a separate per-environment clock.
No copied task, controller tuning, training, engine change, merge or push.

## Tasks and verification

- [x] Audit status/branch/HEAD and existing evidence; verify checksums and the six
  qualification tests; commit previous work as experiment, never GPU success.
- [x] Pin Isaac Lab's `isaac-sim/rl_games@python3.11` dependency by SHA in an
  ignored project dependency layer. Record versions; run all tests without ignores.
- [x] Inspect installed initialization order and test exactly one GPU candidate:
  GPU dynamics/broadphase with CPU readback and tensor target submission, one
  physical scene. Configure before play; save actual settings/view/devices and raw
  motion/contact. Translation/heave 1-env precede full six cases and 16-env.
  If overridden, correct initialization order once; otherwise stop GPU candidate.
- [ ] Add opt-in `physics_rate_kinematic_v1` to the attitude task. Legacy remains
  `policy_rate_absolute_v0`. Submit full-view xyz/xyzw target buffers with selected
  IDs; enforce the qualified backend, keep actual state separate from commands,
  and sample current solved state at policy boundaries. Add behavioral tests first
  for clock, reset/index isolation, coordinate ordering and backend rejection.
- [x] Run real continuous-stage drone 1-env old/new, oracle on/off, seed 145,
  unchanged scripted reference/controller/physics/thresholds. Record raw per-step
  state, first/longest contact, boundary losses, relative twist, rebound/separation
  and original policy settle counts. Oracle: DIAGNOSTIC ONLY / NON-DEPLOYABLE.
- [ ] Run 16-env real task execution, full/partial reset and untouched-env checks
  through the actual environment step/reset chain. Save corrected video and verify
  encoding plus extracted frames. Record four independent statuses: CPU reference,
  GPU candidate, task integration, controller landing. Run full regression, review,
  commit implementation/evidence; stop.

## Review focus

Policy and physics must not both advance the clock. Partial reset must not alter
other environments or pass a short target buffer. The reference must sample solved
state at the current timestamp, never a future target. Startup must reject an
unqualified backend before a runtime teleport fallback is possible. CPU legacy
kinematic velocity writes remain limited and are not GPU-equivalent.

## Execution decisions

User explicitly requests execution on the existing feature branch, so work stays
in `/home/wlsea1/quadcopter_waypoint` and follows the supplied plan without another
approval round. No entity `AGENTS.md` exists; the session-provided instructions apply.
Progress and raw logs: `logs/physics_rate_deck_contact_20261110`.
Deliverable evidence: `benchmarks/physics_rate_deck_contact_20261110`.

## Final outcomes

Previous evidence committed as `ddc7fd3`; six qualification tests/checksums verified.
Dependency SHA `6b3534f29568158e9e29ec8bf83cc88fce5f0cae`, rl_games 1.6.1,
isolated project layer. All six missing files now collect; full regression has
228 passed / 21 subtests / 4 missing-historical-artifact failures, no ignored files.
GPU dynamics + CPU readback passed translation/heave but failed mixed contact in
the six-case 1-env matrix; stopped without 16-env or another GPU route.

CPU first-episode motion and real env.step work at 1/16 envs. Review found that
native CPU twist survives reset and contaminates the initial held reference.
Pose/clock/target and untouched-env checks alone were insufficient acceptance.
Final code rejects this reset before mutation; full/partial reset remain BLOCKED.
The incomplete integration/reset tasks above are deliberately not checked off.
Four same-trajectory CPU drone cases and corrected oracle-off video were saved;
no successful settle. Oracle remains DIAGNOSTIC ONLY / NON-DEPLOYABLE.
No controller redesign, training, merge or push; stop after evidence/implementation commit.
