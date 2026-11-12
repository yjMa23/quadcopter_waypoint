#!/usr/bin/env bash
# Executed commands only. Evidence record: the physical protocol is CLOSED; do not rerun.
cd /home/wlsea1/quadcopter_waypoint || exit 1
export PYTHONNOUSERSITE=1
export PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY

# Necessary RED/GREEN and scoped regression; synthetic inputs only, no Kit.
# The target selection was run repeatedly while implementing; final targeted result: 6 passed.
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py -k target --junitxml=benchmarks/landing_v2/target_progress_v1/red.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py -k target --junitxml=benchmarks/landing_v2/target_progress_v1/green.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py --junitxml=benchmarks/landing_v2/target_progress_v1/training.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2 --junitxml=benchmarks/landing_v2/target_progress_v1/regression.xml

# Source/config freeze: f3012ba6c1a265ba69a3a34bb0edf4fd41b42db8.
# Offline preflight: zero environment and optimizer steps.
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -c 'import json; from quadcopter_waypoint.landing_v2.learning_guard import load_protocol, prepare_target; p=load_protocol("configs/landing_v2/experiment_target_progress_v1.yaml"); print(json.dumps(prepare_target(p),indent=2))'

# The sole real PPO start; CPU physics and learner, one thread, no resume.
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python scripts/landing/train.py --headless --device cpu --sim-device cpu --learner-device cpu --num-envs 16 --profile combined_warm --seed 42 --state-source sensor_emulated --experiment configs/landing_v2/experiment_target_progress_v1.yaml --arm fixed --variant bc_init --training-seeds 42 --updates 100 --output-dir outputs/landing_v2/target_progress_v1/fixed > outputs/landing_v2/target_progress_v1/train.log 2>&1

# Training process/Kit exited before the immutable evaluation plan and each sequential worker.
# The three commands below were invoked individually, in this order, after the previous process exited.
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python scripts/landing/run.py --headless --device cpu --num-envs 1 --policy checkpoint --checkpoint outputs/landing_v2/target_progress_v1/fixed/u001.pth --episodes 8 --seed 2000 --profiles approach_static moving_warm rotating_warm combined_warm --stage-mode learned --state-source sensor_emulated --log-mode eval --experiment configs/landing_v2/experiment_target_progress_v1.yaml --panel main_u001 --output-dir outputs/landing_v2/target_progress_v1/evaluation/main_u001 > outputs/landing_v2/target_progress_v1/main_u001.log 2>&1
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python scripts/landing/run.py --headless --device cpu --num-envs 1 --policy checkpoint --checkpoint outputs/landing_v2/target_progress_v1/fixed/u020.pth --episodes 8 --seed 2000 --profiles approach_static moving_warm rotating_warm combined_warm --stage-mode learned --state-source sensor_emulated --log-mode eval --experiment configs/landing_v2/experiment_target_progress_v1.yaml --panel main_u020 --output-dir outputs/landing_v2/target_progress_v1/evaluation/main_u020 > outputs/landing_v2/target_progress_v1/main_u020.log 2>&1
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python scripts/landing/run.py --headless --device cpu --num-envs 1 --policy checkpoint --checkpoint outputs/landing_v2/target_progress_v1/fixed/u100.pth --episodes 8 --seed 2000 --profiles approach_static moving_warm rotating_warm combined_warm --stage-mode learned --state-source sensor_emulated --log-mode eval --experiment configs/landing_v2/experiment_target_progress_v1.yaml --panel main_u100 --output-dir outputs/landing_v2/target_progress_v1/evaluation/main_u100 > outputs/landing_v2/target_progress_v1/main_u100.log 2>&1

# No qualified main candidate: extension NOT_RUN; close root budget without further physical steps.
# One independent read-only review, then the sole post-run error-reporting fix (no Kit).
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py -k evaluation_audit_failure --junitxml=benchmarks/landing_v2/target_progress_v1/review_red.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py -k evaluation_audit_failure --junitxml=benchmarks/landing_v2/target_progress_v1/review_green.xml
