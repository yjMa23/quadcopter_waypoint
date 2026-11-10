#!/usr/bin/env bash
# Replay this fix's checks; the final full suite intentionally reports missing historical assets.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TASK_PY=${TASK_PY:-/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python}
export PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint"
export PYTHONUNBUFFERED=1
RUN_DIR=${RUN_DIR:-logs/native_reset_fix_replay}

for count in 1 16; do
  "$TASK_PY" scripts/rl_games/check_physics_rate_task_integration.py \
    --headless --device cpu --num_envs "$count" --reset-cycles 10 --rollout-steps 256 \
    --output "$RUN_DIR/integration_${count}env.json"
done

for seed in 145 146 147; do
  video_args=()
  if [ "$seed" = 145 ]; then video_args=(--video); fi
  "$TASK_PY" scripts/rl_games/compare_physics_rate_drone_contact.py \
    --headless --device cpu --mode physics_rate_kinematic_v1 --oracle off \
    --post-loss-physics-substeps 0 --post-settle-policy-steps 25 --seed "$seed" \
    "${video_args[@]}" --output-dir "$RUN_DIR/follow_through_$seed"
done

# Old semantics only: this is not corrected GPU backend qualification.
"$TASK_PY" scripts/rl_games/check_px4_continuous_stage_gpu_smoke.py \
  --headless --device cuda:0 --output "$RUN_DIR/legacy_gpu_smoke.json"
"$TASK_PY" -m pytest -q tests/test_deck_kinematic_motion.py tests/test_physics_rate_deck_contact.py \
  --junitxml="$RUN_DIR/targeted.junit.xml"

# All four original inputs listed in docs/native_reset_resolution.md must be restored
# before this can pass on 5090. No skip/ignore flags are applied here.
"$TASK_PY" -m pytest -q tests --junitxml="$RUN_DIR/full_suite.junit.xml"
