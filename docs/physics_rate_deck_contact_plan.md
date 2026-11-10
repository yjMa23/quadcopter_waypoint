# Physics-rate deck contact execution plan — 2026-11-09

Goal: reproduce the 5090 runtime and qualify solver-consistent moving-deck contact,
without PPO or an S7 success requirement. Binding scope: the user request and
`RL_PROJECT_FINAL_RESEARCH_TARGET.md`. Baseline: clean `3b0d3d6`.

1. Record installed runtime and run existing targeted tests, 1/16-env smoke and
   frozen contact-retention runner. Keep original logs and distinguish missing
   dependencies, cross-runtime reproduction and physical behavior.
2. Add a simple rigid-body A/B probe using the production deck geometry/material,
   0.01 s physics step and four-step policy interval. Compare policy pose/velocity
   writes with next-physics-step kinematic targets on identical trajectories.
   Record target, raw realized pose/velocity, force, contact and policy phase.
   Verify static, translation, heave, rotation and upward separation, 1/16 envs.
3. Only if measurements support the hypothesis, add an opt-in
   `physics_rate_kinematic_v1` mode to the existing attitude deck path. Preserve
   `policy_rate_absolute_v0` by default. Reset teleports initialize state; runtime
   targets use end-of-substep timestamps and solver-derived velocities.
   Test quaternion ordering, full-view indexed buffers, cache refresh, reset
   isolation and unchanged legacy chronology before integration.
4. Repeat the same drone diagnosis in a separate runner (historical output and
   reproduction gates stay frozen). Report oracle-only continuity and remaining
   controller limitations. Preserve per-step CSV/JSON and a video, update README,
   review the diff, run relevant regression checks and commit without merge/push.

Acceptance: measured target tracking and solver velocity agree at physics rate;
continuous contact under supported mild motions and genuine loss after upward
separation; no policy-boundary teleport in the opt-in path; isolated partial
reset; default old task behavior unchanged. Thresholds/material/controller/reward
are frozen. A failed hypothesis is an evidence-backed stop, not a tuning prompt.

Execution notes: direct execution in the user-requested clean branch/workspace;
no environment installs/upgrades in another project. Runtime artifacts live under
`logs/physics_rate_deck_contact_20261109`; selected evidence is retained separately.

Final state: Step 1 reproduced the historical GPU behavior. Step 2 supports the
motion/contact hypothesis on CPU (1/16 envs), but GPU tensor targets are unavailable
and the tested USD routes do not move the deck. Step 3 therefore did not enter
production implementation. Step 4 delivered evidence, tests, the legacy video and
the acceptance report; corrected GPU, partial-reset and corrected-drone regression
remain blocked. No successful-fix commit, merge, push or subsequent research stage.
