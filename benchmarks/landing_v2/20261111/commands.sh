#!/usr/bin/env bash
# Actual command record. Training/collection budgets are consumed; this file was not rerun as a batch.
# Existing experiment summaries refuse overwrite. Use saved artifacts for inference/validation.
cd /home/wlsea1/quadcopter_waypoint || exit 1
export TASK_PY=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
export PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint"
export PYTHONNOUSERSITE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY

# Historical teacher collector predates the quota fix; reuse its preserved teacher.pt/hash for exact data replay.
"$TASK_PY" scripts/landing/collect_teacher.py --headless --device cpu --num-envs 16 --output-dir outputs/landing_v2/teacher
"$TASK_PY" scripts/landing/train_bc.py --headless --device cpu --num-envs 16 --dataset outputs/landing_v2/teacher/teacher.pt --epochs 30 --output-dir outputs/landing_v2/bc
# Pilot training/evaluator behavior is preserved at commit941963d; current source includes later bug fixes.
"$TASK_PY" scripts/landing/train.py --headless --device cpu --sim-device cpu --learner-device cuda:0 --num-envs 16 --variant scratch --training-seeds 42 --updates 1 --output-dir outputs/landing_v2/cuda_learner_start
"$TASK_PY" scripts/landing/train.py --headless --device cpu --sim-device cpu --learner-device cpu --num-envs 16 --variant scratch --training-seeds 42 --updates 500 --resume outputs/landing_v2/cuda_learner_start/scratch_42/final.pth --output-dir outputs/landing_v2/pilot_scratch42
"$TASK_PY" scripts/landing/train.py --headless --device cpu --sim-device cpu --learner-device cpu --num-envs 16 --variant all --training-seeds 43 --updates 500 --bc-init outputs/landing_v2/bc/best_bc.pth --output-dir outputs/landing_v2/pilot_seed43
"$TASK_PY" scripts/landing/train.py --headless --device cpu --sim-device cpu --learner-device cpu --num-envs 16 --variant bc_init --training-seeds 42 --updates 500 --bc-init outputs/landing_v2/bc/best_bc.pth --output-dir outputs/landing_v2/pilot_bc42

# Corrected-source release checks. Full argv for every release/video subprocess is in the adjacent JSON files.
"$TASK_PY" scripts/landing/check_runtime.py --headless --device cpu --num-envs 16 --authority-only --output-dir outputs/landing_v2/authority_green
"$TASK_PY" scripts/landing/check_runtime.py --headless --device cpu --num-envs 16 --output-dir outputs/landing_v2/runtime_release16
"$TASK_PY" scripts/landing/check_runtime.py --headless --device cpu --num-envs 1 --output-dir outputs/landing_v2/runtime_release1
"$TASK_PY" scripts/landing/train.py --headless --sim-device cpu --learner-device cpu --variant scratch --training-seeds 42 --restore-only --resume outputs/landing_v2/pilot_scratch42/scratch_42/final.pth --output-dir outputs/landing_v2/restore_only
"$TASK_PY" scripts/landing/run.py --headless --device cpu --num-envs 16 --episodes 32 --seed 2000 --profiles approach_static moving_warm rotating_warm combined_warm --compare-checkpoints outputs/landing_v2/bc/best_bc.pth outputs/landing_v2/pilot_scratch42/scratch_42/final.pth outputs/landing_v2/pilot_seed43/scratch_43/final.pth outputs/landing_v2/pilot_bc42/bc_init_42/final.pth outputs/landing_v2/pilot_seed43/bc_init_43/final.pth --log-mode train --output-dir outputs/landing_v2/comparison_release
"$TASK_PY" scripts/landing/run.py --headless --device cpu --num-envs 16 --episodes 3 --seed 145 --profiles static_easy translation_easy heave_easy --reward-check --output-dir outputs/landing_v2/easy_release
"$TASK_PY" scripts/rl_games/check_physics_rate_task_integration.py --headless --device cpu --num_envs 1 --output outputs/landing_v2/legacy_cpu1.json
"$TASK_PY" scripts/rl_games/check_physics_rate_task_integration.py --headless --device cpu --num_envs 16 --output outputs/landing_v2/legacy_cpu16.json
"$TASK_PY" scripts/rl_games/check_px4_continuous_stage_gpu_smoke.py --headless --device cuda:0 --num_envs 16 --output outputs/landing_v2/legacy_gpu.json
"$TASK_PY" scripts/landing/check_runtime.py --headless --device cpu --num-envs 16 --describe-model --output-dir outputs/landing_v2/model_description

# Full history ran once before review fixes; it returned four known missing-asset failures.
"$TASK_PY" -m pytest -q tests --junitxml=outputs/landing_v2/final_full_suite.xml
# Final targeted suite after all source fixes:46 passed.
"$TASK_PY" -m pytest -q tests/landing_v2
# Sourced ROS system interpreter discovers dependencies; its Python3.10 plugins are isolated from contract pytest.
bash -c 'source /opt/ros/humble/setup.bash; python3 scripts/landing/check_px4.py --mode sitl --output-dir outputs/landing_v2/px4_final_isolated'

"$TASK_PY" scripts/landing/check_runtime.py --headless --device cpu --num-envs 16 --state-boundary-only --output-dir outputs/landing_v2/state_boundary
