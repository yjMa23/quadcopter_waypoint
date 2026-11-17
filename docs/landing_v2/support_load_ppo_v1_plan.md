# support_load_ppo_v1 Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans. User explicitly authorizes implementation and the bounded experiment without a separate approval gate.

**Goal:** Execute one bounded PPO warm-start experiment against the frozen 27/32 support-load baseline.

**Architecture:** Keep stock rl_games and physical/control behavior. Resolve terminal events once, explicitly migrate the frozen parent into a new PPO experiment, and extend existing durable admission and diagnostics.

**Tech Stack:** Existing Isaac CPU environment, PyTorch, rl_games, pytest.

**Spec:** User request in `/home/wlsea1/.codex/attachments/7387cc0f-737d-4fda-8099-010872d0a8d5/Pasted text.txt`.

## Global Constraints

- Work in `/home/wlsea1/quadcopter_waypoint`, branch `feat/landing-v2-support-load-ppo`; no reset/stash, dependency upgrades, push or merge.
- Keep route-a-support-load-v3, observations/actions, physics, dynamics, safety and evaluator success criteria frozen.
- Parent `outputs/landing_v2/target_progress_v1/fixed/u020.pth`; SHA256 `206ca0cf6d08149b8333da1be3e57db37e83a3db341983fa60948cf3219b54b6`; input RMS `70cb20353f6f6d7762c0eda140ca14e027a83a20aa7cec73331f2ff4f3c7a1d7`.
- Protocol `landing-v2-support-load-ppo-20261117-01`; seed42, combined_warm seeds1000–1127; N16 CPU, one thread, H64, minibatch1024, five mini epochs, fixed LR3e-5, gamma .99, tau .95.
- One start; at most 20 updates/20480 training transitions/100 Adam attempts. Only u010/u020 evaluation; flight KL>.03 or parent probe KL>.15 stops learning. No retry or refund.
- Evaluation at most 128 attempts/32000 reserved transitions; reserve250 per episode; no extra physical smoke/debug. Freeze implementation before any physics.
- Only risk-focused tests plus at most one tests/landing_v2 regression. All added/modified functions/classes require concise English docstrings.

## Review Focus

- Raw success coincides with abort or deadline: reward, reason and bootstrap must agree.
- Fatal occurs earlier than abort: the latched fatal code must survive.
- Warm-start must copy all model/RMS tensors, preserve value pairing and discard optimizer/RNG/counters.
- New protocol must never admit old closed ledgers or unregistered checkpoints/seeds.
- Guards and failed/interrupted rollouts must charge actual interactions/Adam attempts without retries.

### Task 1: Unified terminal events

**Files:** `landing_v2/evaluator.py`, `landing_v2/checkpoint.py`, `tasks/direct/ship_landing_v2/env.py` under `source/quadcopter_waypoint/quadcopter_waypoint`; new `tests/landing_v2/test_terminal_events.py`.

**Interfaces:** Expose a no-Kit testable per-row terminal event resolver in evaluator.py. It resolves latched fatal > other evaluator failure/control_abort > success > unsuccessful deadline; external cuts remain truncations. checkpoint metadata contains explicit reward_event_version/hash. Existing coefficient reward_hash remains unchanged; strict PPO resume validates event semantics.

- [x] Write failing no-Kit tests for once-only abort/deadline -30, boundary success, abort+raw success no +80, latched fatal priority, multiple reasons/repeated consumption and partial reset, external-cut bootstrap.
- [x] Run only these tests with the existing Isaac venv and project PYTHONPATH; confirm expected failure.
- [x] Implement resolver and use its result for environment reward, terminal logs, reasons and bootstrap. Keep physical controller and evaluator success criteria unchanged. Log per-episode success/failure event counts; trace event booleans where needed. Version new deadline/abort event semantics explicitly in metadata/hash. Preserve old non-resume checkpoint evaluation compatibility.
- [x] Run new tests and directly related lifecycle/reward tests; record command/XML and result. Do not run whole suite.
- [x] Commit implementation and tests only, with a concise evidence report in ignored outputs.

### Task 2: Warm-start, protocol and durable diagnostics

**Files:** `landing_v2/checkpoint.py`, `training.py`, `learning_guard.py`; `scripts/landing/train.py`, `_runtime.py`, `run.py`; new config and focused tests.

**Interfaces:** Explicit `--ppo-warm-start` distinct from resume/BC; current-contract u000; parent diagnostic probe from archived actor-authority raw39D observations. Extend existing BudgetLedger, preserve legacy protocols.

- [x] Add failing tests for full parent model equality, empty Adam, fresh seed42/counters, frozen RMS on real training forward, strict migration validation and registered protocol/seed/checkpoint/budget enforcement.
- [x] Implement exact new configuration and admission. Use current parent control/reward migration bound to SHA256, without changing global strict validation or using evaluation-only exemption.
- [x] Activate frozen RMS, first actual loss forward comparison, EpisodeProgress and optimizer reservation for new protocol; parameterize fixed LR and transitions by actual protocol N×H. Use parent probe KL rather than BC-MSE stop. Record LR, RMS, first forward, flight/parent KL, mu/sigma, critic/value scales and terminations each update.
- [x] Register immutable main_u010/main_u020 candidates after training, then exactly one locked candidate/hash for confirm_parent (u000) and confirm_candidate (selected point) seeds2008–2015 only after all development gates pass. Adapt run.py panel-result audit to new protocol. Lock ranking total success descending, mean(T) ascending (failures T=10), update ascending. Keep all27 baseline successes and all6 BC successes; solve at least2 of5 deadlines; no fatal/premature/non-success abort. Confirmation requires total and every profile no lower than u000 and zero fatal/premature/abort; never select a fallback.
- [x] Parent probe uses archived support_load_v1/evaluation/candidate raw observation rows whose public supervisor indicates actor authority; deterministic selection and fingerprint, no teacher/BC dataset. Preserve value head and value RMS pairing. Reset Python/NumPy/Torch to42 after model-only copy, never restore parent RNG. Admission must count each real Adam invocation before validation/step and successful returns separately. Save bounded rollout diagnostics only; no unbounded training traces.
- [x] Verify no-Kit initialization, strict budget/candidate/new-seed admission, baseline fingerprints and behavioral compatibility. Run focused tests and at most one whole landing_v2 regression for the entire task.
- [x] Commit all code/config before physics; record actual HEAD and source/config/parent fingerprints.

### Task 3: Sole training, conditional evaluation and report

**Files:** `benchmarks/landing_v2/support_load_ppo_v1/` evidence/reporting scripts; `docs/landing_v2/support_load_ppo_v1.md`.

- [x] Run offline preflight at frozen HEAD. Start sole training launch, charge every rollout/Adam attempt, save every update, no evaluation at u010. Stop at u020 or declared guard/technical stop, close Kit.
- [x] Evaluate only completed guard-qualified u010 then u020 on original four profiles×2000–2007. Reuse 27/32 baseline after contract checks.
- [x] Apply all development gates and fixed ranking mean(T), with failures T=10. Lock one candidate/hash before conditional paired u000/candidate panels on2008–2015. No3000–3063.
- [x] Close ledger, write JSON/CSV/commands/validation/initialization evidence and one-page-first report. Separate old/new reward returns; analyze milestones, approach progress, stage/z action, contact and critic diagnostics. State all skipped work and sole next issue.
- [x] Verify artifacts, get code review, commit results separately, stop without further experiment/push/merge.
