# Execution record only. Do not rerun the non-retryable experiment.
cd /home/wlsea1/quadcopter_waypoint || exit 1
export PYTHONNOUSERSITE=1
export PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY

# Initial read-only audit.
git status --short
git branch --show-current
git rev-parse HEAD
git log -5 --oneline
git switch -c feat/landing-v2-support-load-ppo

# Offline report parser verification: all32 archived episodes, 27 successes;
# five historical deadline returns receive an explicitly offline -30 correction.
python3 -m py_compile benchmarks/landing_v2/support_load_ppo_v1/analyze.py
#!/usr/bin/env bash
# Historical execution record: initial RED with eight expected failures.
PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_terminal_events.py --junitxml=outputs/landing_v2/support_load_ppo_v1/validation/task1-red.xml

# Expanded RED after environment integration tests: thirteen expected failures.
PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_terminal_events.py --junitxml=outputs/landing_v2/support_load_ppo_v1/validation/task1-red.xml

# Interim verification: five failures, nineteen passes because the preceding edit script used unavailable `python`.
PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_terminal_events.py tests/landing_v2/test_lifecycle.py tests/landing_v2/test_reward.py tests/landing_v2/test_support_load.py::test_executed_authority_abort_and_normal_unload_are_distinct tests/landing_v2/test_training.py::test_semantic_versions_reject_but_device_profile_changes_are_explicit tests/landing_v2/test_training.py::test_intrinsic_horizon_zeroes_value_and_external_cut_uses_terminal_next_obs tests/landing_v2/test_training.py::test_resume_rejects_incompatible_optimizer_and_rollout_configuration --junitxml=outputs/landing_v2/support_load_ppo_v1/validation/task1-green.xml

# Interim GREEN after applying environment edits with the existing interpreter: twenty-four passes.
PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_terminal_events.py tests/landing_v2/test_lifecycle.py tests/landing_v2/test_reward.py tests/landing_v2/test_support_load.py::test_executed_authority_abort_and_normal_unload_are_distinct tests/landing_v2/test_training.py::test_semantic_versions_reject_but_device_profile_changes_are_explicit tests/landing_v2/test_training.py::test_intrinsic_horizon_zeroes_value_and_external_cut_uses_terminal_next_obs tests/landing_v2/test_training.py::test_resume_rejects_incompatible_optimizer_and_rollout_configuration --junitxml=outputs/landing_v2/support_load_ppo_v1/validation/task1-green.xml

# Trace precision RED: one expected failure before preserving Python scalar precision.
PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_terminal_events.py::test_terminal_settlement_preserves_dense_trace_precision --junitxml=outputs/landing_v2/support_load_ppo_v1/validation/task1-trace-red.xml

# Final GREEN: twenty-five passes in 0.86 seconds.
PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_terminal_events.py tests/landing_v2/test_lifecycle.py tests/landing_v2/test_reward.py tests/landing_v2/test_support_load.py::test_executed_authority_abort_and_normal_unload_are_distinct tests/landing_v2/test_training.py::test_semantic_versions_reject_but_device_profile_changes_are_explicit tests/landing_v2/test_training.py::test_intrinsic_horizon_zeroes_value_and_external_cut_uses_terminal_next_obs tests/landing_v2/test_training.py::test_resume_rejects_incompatible_optimizer_and_rollout_configuration --junitxml=outputs/landing_v2/support_load_ppo_v1/validation/task1-green.xml

# Offline archive replay: parent stock ModelBuilder evaluated all6,312 raw39D
# observations one at a time, matching recorded deterministic action exactly.
# Evidence: outputs/landing_v2/support_load_ppo_v1/archive_actor_replay.json.
#!/usr/bin/env bash
# Executed Task2 verification commands in chronological order. No Kit or physical steps.
# Run from /home/wlsea1/quadcopter_waypoint. Initial failures are deliberate RED checks.
export PYTHONNOUSERSITE=1
export PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint
TASK2_PY=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
# RED: 4 failed; missing warm-start API/module/canonical protocol.
"$TASK2_PY" -m pytest tests/landing_v2/test_support_load_ppo.py -q
# GREEN: 4 passed after model-only migration/probe/frozen RMS and budget implementation.
"$TASK2_PY" -m pytest tests/landing_v2/test_support_load_ppo.py -q
# Interim: 5 passed, 1 failed (preflight tuple/list JSON roundtrip equality).
"$TASK2_PY" -m pytest tests/landing_v2/test_support_load_ppo.py -q
# GREEN: real stock H64 synthetic update and failed optimizer admission count, 1 passed.
"$TASK2_PY" -m pytest tests/landing_v2/test_support_load_ppo.py::test_real_stock_update_and_failed_adam_invocation -q
# RED: 1 failed; tampered u000 was not yet rejected before plan freezing.
"$TASK2_PY" -m pytest tests/landing_v2/test_support_load_ppo.py::test_plan_rejects_changed_u000_and_unauthorized_confirmation -q
# GREEN: exact preflight/u000/admission targeted checks, 3 passed.
"$TASK2_PY" -m pytest tests/landing_v2/test_support_load_ppo.py::test_no_kit_preflight_isolated_root tests/landing_v2/test_support_load_ppo.py::test_plan_rejects_changed_u000_and_unauthorized_confirmation tests/landing_v2/test_support_load_ppo.py::test_registered_plan_main_and_confirmation_seed_admission -q
# GREEN: CLI/canonical protocol and exact20-update/100-Adam limits, 2 passed.
"$TASK2_PY" -m pytest tests/landing_v2/test_support_load_ppo.py::test_cli_requires_explicit_warm_start_and_exact_parameters tests/landing_v2/test_support_load_ppo.py::test_exact_twenty_update_and_hundred_adam_attempt_limits -q
# RED: 1 failed; main_u020 could precede main_u010.
"$TASK2_PY" -m pytest tests/landing_v2/test_support_load_ppo.py::test_main_panels_are_ordered_and_nonfinite_kl_is_technical -q
# GREEN: ordered main panels and nonfinite diagnostics now rejected, 1 passed.
"$TASK2_PY" -m pytest tests/landing_v2/test_support_load_ppo.py::test_main_panels_are_ordered_and_nonfinite_kl_is_technical -q
# The session's ONLY whole landing_v2 regression: 114 passed, 9 SDK deprecation warnings.
"$TASK2_PY" -m pytest tests/landing_v2 -q --junitxml=outputs/landing_v2/support_load_ppo_v1/validation/landing_v2-regression.xml > outputs/landing_v2/support_load_ppo_v1/validation/landing_v2-regression.txt 2>&1
# Read-only quality/fingerprint checks; no new environment interactions.
git diff --check
"$TASK2_PY" - <<'PY'
import json
from quadcopter_waypoint.landing_v2.learning_guard import load_protocol,source_fingerprint
from quadcopter_waypoint.landing_v2.checkpoint import digest
p=load_protocol('configs/landing_v2/experiment_support_load_ppo_v1.yaml')
print(json.dumps(dict(protocol_sha256=digest(p),source=source_fingerprint()),indent=2))
PY
