# Bounded experiment review record

## task-1-review.md

### Spec Compliance

- ✅ Spec compliant for the reviewed task: the no-Kit resolver implements fatal/evaluator-failure/abort/success/deadline priority and once-only per-row reward edges (`source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/evaluator.py:37`). Indexed reset clears the corresponding event latches (`evaluator.py:90`).
- ✅ Environment reward, done masks, episode reason/counts and final trace event use the same resolution (`source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env.py:388`). Abort/deadline failure settlement uses the existing reward coefficients; physical evaluator success criteria, controller, observations and actions are unchanged by the diff.
- ✅ Explicit event version/hash are added separately from the unchanged coefficient reward hash, strict resume checks both, and non-resume legacy evaluation does not require them (`source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/checkpoint.py:82`, `checkpoint.py:117`).
- ✅ Required cases are covered by focused no-Kit tests, including real `_get_dones` serialization through AST extraction (`tests/landing_v2/test_terminal_events.py:43`, `test_terminal_events.py:135`, `test_terminal_events.py:174`). Added functions have English documentation.
- ⚠️ Cannot verify from diff: native `DirectRLEnv.step` callback ordering after moving terminal settlement into `_get_dones` (`env.py:388`, `env.py:488`). The attempted SDK source path `.deps/physics-rate/site-packages/isaaclab/envs/direct_rl_env.py` was absent; AST tests do not exercise that native callback sequence. The controller should confirm the supported SDK calls `_get_dones` before `_get_rewards` and resets afterward. No Kit run was performed, as requested.
- ⚠️ Cannot independently establish deployed simulator behavior or the reported `git diff --check` result from the supplied diff/XML alone. These are verification limits, not observed defects.

### Strengths

- `evaluator.py:37`: priority is explicit and reason/event state is latched per row, preventing multiple causes or repeated resolution from paying duplicate penalties.
- `env.py:405`: terminal reward is settled after all policy-step samples, so simultaneous abort suppresses the raw success bonus without changing evaluator physics.
- `env.py:416`: final trace settlement preserves existing Python scalar precision; the dedicated regression test checks the previously observed precision loss (`test_terminal_events.py:196`).
- `checkpoint.py:117`: event semantics are independently versioned and enforced for strict PPO resume without preventing legacy evaluation.

### Issues

#### Critical (Must Fix)

- None found.

#### Important (Should Fix)

- None found.

#### Minor (Nice to Have)

- None requiring a change in this task.

### Checks and Evidence

- Read the supplied task brief, implementation report and `review-cc457f5..f3f0eed.diff`; read the diff once. No tests were rerun and no git, Kit, training or suite commands were run.
- Named risk: stale latest truth could overwrite a latched fatal reason. Focused inspection of unchanged `evaluator.py:99–140` confirms evaluator failures/codes latch and inactive terminal rows do not rewrite them; the new resolver consumes that code rather than latest truth.
- Named risk: event state or trace buffers could leak across policy steps/indexed resets. Focused inspection of unchanged `env.py:310–334` and `env.py:499–550` confirms step reward/trace buffers reset at policy-step entry and selected rows call evaluator reset.
- Named risk: settlement could occur after reward retrieval in the SDK. Attempted one focused SDK-source check; source was unavailable at the expected dependency path, so the limitation is recorded above.
- Parsed existing XML evidence with Python's standard-library XML parser: `outputs/landing_v2/support_load_ppo_v1/validation/task1-red.xml`: 13 tests, 13 expected failures, 0 errors; `task1-trace-red.xml`: 1 test, 1 expected failure, 0 errors; `task1-green.xml`: 25 tests, 0 failures/errors/skips, 0.863 seconds. Evidence parsing did not execute tests.

### Assessment

**Spec compliance:** Approved.

**Task quality:** Approved.

**Reasoning:** The diff implements the requested terminal semantics with a small resolver and consistent environment/checkpoint integration. The supplied focused test evidence is readable and green; native SDK callback sequencing remains an explicitly unverified integration assumption.


## freeze-review.md

# Task 2 and whole-implementation freeze review

Reviewed HEAD: `bc85cb21ee0561e0e3b9c118255756829d437db6` (`cc457f5..bc85cb2`).

**Assessment: Needs fixes before physical execution.** Two P2 correctness gaps; no critical issues found. Implementation is otherwise compliant with the bounded experiment's substantive requirements.

## Must fix

1. **P2 — Returned training interactions can disappear from actual consumption on a diagnostic failure.** `source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/training.py:214–224` calls the returned-step ledger update only after terminal deep-copy, `EpisodeProgress.consume`, and JSON serialization. A successful `super().env_step` followed by duplicate-terminal validation, nonfinite terminal serialization, or a diagnostic write error therefore spends physical interaction but leaves `actual_transitions` short by 16. Invocation/reservation totals remain conservative, but the required attempted-versus-returned and partial-rollout accounting is inaccurate precisely on a technical stop. Move `training_step(..., returned=True)` immediately after the real step returns, before diagnostics. Add one focused no-Kit regression that forces post-return diagnostic failure and asserts both the invocation and returned counters remain charged.

   Evidence: extracted the actual `LandingAgent.env_step` AST into a stub-base class, with the base returning one N16 batch and progress processing raising the existing duplicate-env-id error. Result: `returned_batches=1`, ledger calls `[False]`; expected `[False, True]`. This used no simulator, model, optimization, or experiment ledger.

2. **P2 — Report can label a technical stop as promotion GO.** `benchmarks/landing_v2/support_load_ppo_v1/analyze.py:230–234` computes `promoted` from eligible panels/confirmation without excluding `technical`. Consequently a technical stop after completed passing panels (for example a final worker shutdown failure) yields `status="TECHNICAL_STOP"` and `promotion="GO"`. A latched technical stop must veto promotion. Gate `promoted` on the absence of technical stop and verify this combination using an offline synthetic check.

   Evidence: executed only the actual three assignment AST nodes for `technical`, `promoted`, and `outcome` with a technical-stop budget and qualified confirmation/eligible development result. Output: `outcome=TECHNICAL_STOP`, `promoted=True`, `promotion=GO`.

## Compliance and quality findings

- Explicit warm start is hash-bound to the frozen parent and declared original/current control and reward-event contracts. Full model state, input RMS, value RMS, critic and sigma are copied. Optimizer state is required empty and parent RNG/counters are not restored. Current-contract u000, initialization metadata and exact parent probe output verification are present. Global strict resume validation remains strict and evaluation-only migration is not reused for training.
- The actual stock training path freezes only input RMS, hooks the first actual loss forward, checks configured LR 3e-5, and counts Adam attempts before validation with successful returns separately. Critic, value RMS and sigma retain stock behavior. Parent probe uses deterministic, fingerprinted archived raw39D public-authority rows and does not enter loss.
- Sole fixed arm, seed42, combined_warm, N16/H64, minibatch1024, five mini epochs, maximum20 update reservations/20,480 transitions/100 Adam attempts, and CPU execution are wired through the real CLI. The new protocol uses the declared flight/parent KL stops, without BC-MSE or historical no-progress stop.
- Candidate plan hashes u000 and only completed technical/KL-passing u010/u020. Main panels are ordered; all27/all6 retention, at least29 successes, at least two solved baseline failures, and safety gates feed selection. Ranking uses all32 completion times with failures10s and earlier update as final tie breaker. A single locked candidate is compared with u000 on2008–2015, with no fallback. Episode reservations enforce250 each and the global128/32,000 evaluation caps.
- Task1 terminal integration is independently approved. Root verified installed SDK `_get_dones -> _get_rewards -> reset` ordering, resolving that review's outstanding integration question. Reviewed changes do not alter controller, observation, dynamics, evaluator success thresholds, or deterministic actor behavior. Archived parent replay evidence and no-Kit preflight cover baseline compatibility.
- Analyzer is offline artifact processing only: no physics or optimization entry points. It preserves historical recorded returns and labels offline event-adjusted references separately, reconciles trace reward events, provides requested per-seed support-chain/action/contact diagnostics and critic/value update evidence. The technical-promotion issue above is its only blocking finding.
- New/modified functions have English docstrings; complex migration, authority selection, optimizer accounting, RMS and event logic have explanatory comments. Existing style is preserved and modifications are scoped to the experiment.

## Verification scope

Read task-2 brief/report, full execution specification, progress rulings, supplied branch diff and Task1 review. Performed focused reads of relevant integration functions and existing runner only to trace real CLI/accounting/report paths. No broad repository audit or implementation edits.

Parsed existing `outputs/landing_v2/support_load_ppo_v1/validation/landing_v2-regression.xml`:114 tests,0 failures,0 errors,0 skips,17.156s. Did not rerun the suite. Existing report documents9 dependency deprecations. Ran only the two narrow in-memory AST reproductions above; no Kit, physics, optimizer, persistent experiment preflight or budget mutation. `git status --short` was clean before writing this review.

After the two minimal fixes, re-review only their diff and focused verification evidence. Do not repeat the whole regression. Freeze the final actual HEAD/source/config/parent fingerprints before the sole physical launch.


## freeze-rereview.md

# Scoped freeze re-review — cee421c

**Verdict: Approved.** Both P2 findings in `freeze-review.md` are addressed. No new breakage found in the scoped fix diff. The prior freeze review's substantive compliance findings remain applicable; no remaining review blocker prevents the prescribed no-Kit preflight and sole bounded experiment after final fingerprints are captured.

## Finding disposition

- **Returned training interactions — addressed.** `source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/training.py:215–217` now charges `training_step(returned=True)` immediately after the stock step returns, before copying terminal rows, progress validation, or serialization. Invocation admission remains before the step and the later duplicate charge was removed. The English comment explains why the ordering matters. The new real stock-agent synthetic test confirms that a duplicate-terminal diagnostic failure retains one invocation,16 returned transitions and the1024 reservation.
- **Technical-stop promotion — addressed.** `benchmarks/landing_v2/support_load_ppo_v1/analyze.py:231` now requires `not technical` before `promoted` can be true. A technical stop retains `TECHNICAL_STOP` status and cannot emit GO; the positive control confirms an otherwise passing ACTIVE case still emits GO. The test executes the actual production decision assignments and summary promotion expression without running the artifact-writing analyzer loop.

## Evidence reviewed

Read only `.superpowers/sdd/support_load_ppo_v1_plan/review-bc85cb2..cee421c.diff`, the task-2 report's fix section, and existing `validation/task2-fix-red.{txt,xml}` / `task2-fix-green.{txt,xml}` artifacts.

- RED XML:3 tests,2 expected failures,0 errors,0 skips,2.147s. Failures reproduced returned transitions0 versus16 and GO versus NO_GO_FOR_PROMOTION; the ordinary-promotion positive control passed.
- GREEN XML:4 tests,0 failures,0 errors,0 skips,3.732s. Covers both fixes, the ordinary-promotion positive control, and existing real stock H64 synthetic update accounting. Text evidence reports4 existing dependency deprecation warnings.

No tests were rerun; no Kit, physics, model execution, preflight, experiment-ledger mutation, subagents or broad review. The only write was this requested review artifact. The fix remains minimal: one returned-accounting move, one promotion predicate, and focused tests with English documentation.


## artifact-review.md

# Task 3 final artifact audit

**Verdict: Approved.** Final report and result artifacts support the stated bounded SIM_MODEL_ONLY candidate promotion. No factual correction blocks the results commit. No further experiment is required or authorized by this review.

## Reconciled results

- Recomputed all160 CSV rows:32 reused baseline episodes and128 new evaluation episodes. Outcome, reason, elapsed time and recorded return match original per-profile `episodes.json` artifacts for every row.
- Baseline27/32 (8/7/6/6), u01030/32 (8/7/8/7), and u02032/32 match report, summary and ledger. u010 retains27 and resolves3 original deadlines; u020 retains27 and resolves all5. The original BC successes are retained. Safety rows contain no fatal, premature or control_abort. All recorded successful rows meet the original support/unload/hold durations.
- Recomputed all32 T means, using10s for failures: baseline7.876875, u0107.587500, u0207.398125, confirmation parent7.890000 and candidate7.1496875. The uniquely locked candidate is u020 and its hash matches the frozen plan/ledger and actual checkpoint bytes.
- Same-key confirmation on2008–2015 is32 retained,0 lost,0 new, with8/8 per profile for both parent and candidate. Final report, summary confirmation audit and CSV agree. The raw runtime/ledger auxiliary development-key retained/lost/new fields remain preserved and are explicitly disclosed as inapplicable; they do not contradict the correctly recomputed same-seed promotion audit.
- Every new evaluation episode has exactly one success or failure reward event matching its outcome. Maximum recorded trace/episode reward-sum discrepancy across panels is below8e-6. Old baseline recorded versus offline event-adjusted returns remain distinctly labeled and reconcile with the report.
- The five recovered deadline milestone rows, reported height-threshold times and contact-force maxima agree with CSV evidence. Report describes more rapid approach without claiming a changed success criterion or attributing isolated effects to H64/reward events.

## Training, budget and freeze

-20 sequential update rows, every guard OK; actual LR3e-5 throughout; one unchanged input RMS digest; all real first-forward error fields0. Maximum flight KL0.002938162535429001 and parent KL0.038429662585258484 match the report. Aggregated training terminal events are36 successes/44 failures.
- Ledger status is COMPLETE, fixed arm BUDGET_COMPLETE, one start,20 update attempts,20,480 reserved/returned/optimized training transitions,100 Adam attempts and100 returns. Evaluation has128 attempted episodes,32,000 reserved transitions and24,068 calls/returns. Per-panel returns6082/5932/6323/5731 reconcile to the report. Total reservations52,480 and actual returns44,548 are correct.
- All16 new per-profile manifests identify frozen execution HEAD `cee421c9239d52aa57bd0a0e8927acfce95af3d0`, N1 CPU,100Hz physics/25Hz policy and10s deadline. Independently hashed current tracked source (using the recorded exclusion rule), YAML file and original parent: all match freeze fingerprints. All21 saved u000–u020 checkpoint byte hashes match fingerprints.json.
- Initialization and validation artifacts identify full-parent equality, empty Adam, seed42/counters0, the one114-case whole regression and the subsequent four targeted fix checks. No second overall regression is claimed. Core physical commands in commands.sh match ledger training/panel commands and prescribed order; root is appending final reporting/closure records.

## Artifact clarity follow-up — resolved

The generic metadata defaults are now explicitly labeled by `generic_metadata_note` in fingerprints.json and summary.freeze. Both contain `executed_resolved_params`, independently compared equal to the original u020 manifest metadata.params. Verified actual H64/minibatch1024/five mini epochs/fixed LR3e-5/no LR schedule/N16/gamma.99/tau.95. This is artifact-only clarification; original freeze evidence and execution source/configuration remain unchanged. No outstanding artifact issue remains.

## Scope

Read task-3 brief, final report, requested JSON/CSV/command artifacts and selective existing raw episode/manifests. Performed only standard-library artifact parsing, aggregation and hashing; no tests, suite, Kit, model inference, optimization, new physics, ledger mutation or source changes. The only write was this requested review. This is an artifact consistency audit, not independent replay of physical traces. Remaining limitation is honestly stated: untouched reserved3000–3063 generalization has not been evaluated; no extra work should start automatically.
