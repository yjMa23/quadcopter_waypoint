#!/usr/bin/env bash
# Replay individual commands from this checkout; JSON gates are authoritative.
# The reset checks are EXPECTED BLOCKED and full pytest is EXPECTED 4 failures
# until the native reset limitation / missing historical artifacts are resolved.
cd /home/wlsea1/quadcopter_waypoint || exit 1
TASK_PY=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
export PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint"
export PYTHONUNBUFFERED=1
RUN_DIR=logs/physics_rate_deck_contact_20261110/replay
mkdir -p "$RUN_DIR"

# Optional dependency reconstruction, entirely inside the project layer:
# uv pip install --python "$TASK_PY" --target .deps/physics-rate/site-packages \
#   --no-deps -r scripts/rl_games/requirements_physics_rate_tests.txt
# Installed SHA: 6b3534f29568158e9e29ec8bf83cc88fce5f0cae (rl_games 1.6.1).

# Unique GPU candidate; native CPU Tensor readback/target API, one GPU-dynamics scene.
# Translation/heave 1-env passed motion/contact before the six-scene matrix.
"$TASK_PY" scripts/rl_games/probe_physics_rate_deck_contact.py --headless --device cpu \
  --num_envs 1 --target-api tensor --gpu-cpu-readback --scenarios translation heave \
  --output-dir "$RUN_DIR/gpu_cpu_readback_1env"
# The short subset intentionally lacks the six-case matrix; do not call qualify_probe PASS.
# Full 1-env matrix FAILS mixed continuous contact. Stop GPU here; do not run GPU 16-env.
"$TASK_PY" scripts/rl_games/probe_physics_rate_deck_contact.py --headless --device cpu \
  --num_envs 1 --target-api tensor --gpu-cpu-readback \
  --output-dir "$RUN_DIR/gpu_cpu_readback_matrix_1env"

# Selected CPU backend first-episode real drone A/B, existing diagnostic oracle on/off.
# All oracle-on artifacts: DIAGNOSTIC ONLY / NON-DEPLOYABLE.
"$TASK_PY" scripts/rl_games/compare_physics_rate_drone_contact.py --headless --device cpu \
  --mode physics_rate_kinematic_v1 --oracle on --output-dir "$RUN_DIR/drone_new_oracle_on"
"$TASK_PY" scripts/rl_games/compare_physics_rate_drone_contact.py --headless --device cpu \
  --mode physics_rate_kinematic_v1 --oracle off --video --output-dir "$RUN_DIR/drone_new_oracle_off"
"$TASK_PY" scripts/rl_games/compare_physics_rate_drone_contact.py --headless --device cpu \
  --mode policy_rate_absolute_v0 --oracle on --output-dir "$RUN_DIR/drone_old_oracle_on"
"$TASK_PY" scripts/rl_games/compare_physics_rate_drone_contact.py --headless --device cpu \
  --mode policy_rate_absolute_v0 --oracle off --output-dir "$RUN_DIR/drone_old_oracle_off"

# Real env.step and reset minimum reproductions. Final JSON status = BLOCKED.
"$TASK_PY" scripts/rl_games/check_physics_rate_task_integration.py --headless --device cpu \
  --num_envs 1 --output "$RUN_DIR/integration_1env.json"
"$TASK_PY" scripts/rl_games/check_physics_rate_task_integration.py --headless --device cpu \
  --num_envs 16 --output "$RUN_DIR/integration_16env.json"

# 4 new behavioral tests pass; rejecting stale reset is not acceptance of reset support.
"$TASK_PY" -m pytest -q tests/test_deck_kinematic_motion.py
# Full regression: no ignored files. 228 passed, 21 subtests passed, 4 missing-artifact failures.
"$TASK_PY" -m pytest -q tests

# Video verification after a successful oracle-off first-episode run.
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames,duration \
  -of json "$RUN_DIR/drone_new_oracle_off/corrected.mp4"
ffmpeg -v error -i "$RUN_DIR/drone_new_oracle_off/corrected.mp4" -f null -
