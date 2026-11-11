#!/usr/bin/env bash
# Executed argv only; evidence record, not an instruction to rerun consumed experiments.
cd /home/wlsea1/quadcopter_waypoint || exit 1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint"
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY

/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py -k 'update_metrics or fixed_rollout or diagnostic_restores or recovery_cli or training_reservations or evaluation_admission or deterministic_action_preserves'
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py -k 'update_metrics or fixed_rollout or diagnostic_restores or recovery_cli or training_reservations or evaluation_admission or deterministic_action_preserves'
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py -k 'real_evaluator or real_stock_runner'
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py -k 'real_evaluator or real_stock_runner'
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py -k 'incomplete_ledger or constructing_bc'
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2 --junitxml=benchmarks/landing_v2/recovery_v1/regression.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python scripts/landing/train.py --headless --device cpu --sim-device cpu --learner-device cpu --num-envs 16 --profile approach_static --seed 42 --experiment configs/landing_v2/experiment_recovery_v1.yaml --arm fixed --variant all --training-seeds 42 --updates 500 --output-dir outputs/landing_v2/recovery_v1/fixed
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python scripts/landing/run.py --headless --device cpu --num-envs 1 --policy checkpoint --checkpoint outputs/landing_v2/bc/best_bc.pth --episodes 8 --seed 2000 --profiles approach_static moving_warm rotating_warm combined_warm --stage-mode learned --state-source sensor_emulated --log-mode train --experiment configs/landing_v2/experiment_recovery_v1.yaml --panel bc --output-dir outputs/landing_v2/recovery_v1/evaluation/bc
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python scripts/landing/train.py --headless --device cpu --sim-device cpu --learner-device cpu --num-envs 16 --profile approach_static --seed 42 --state-source sensor_emulated --experiment configs/landing_v2/experiment_recovery_v1.yaml --arm adaptive --variant bc_init --training-seeds 42 --updates 20 --output-dir outputs/landing_v2/recovery_v1/adaptive
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python scripts/landing/train.py --headless --device cpu --sim-device cpu --learner-device cpu --num-envs 16 --profile approach_static --seed 42 --state-source sensor_emulated --experiment configs/landing_v2/experiment_recovery_v1.yaml --arm fixed --variant bc_init --training-seeds 42 --updates 20 --output-dir outputs/landing_v2/recovery_v1/fixed
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python scripts/landing/run.py --headless --device cpu --num-envs 1 --policy checkpoint --checkpoint outputs/landing_v2/recovery_v1/adaptive/u001.pth --episodes 8 --seed 2000 --profiles approach_static moving_warm rotating_warm combined_warm --stage-mode learned --state-source sensor_emulated --log-mode train --experiment configs/landing_v2/experiment_recovery_v1.yaml --panel adaptive --output-dir outputs/landing_v2/recovery_v1/evaluation/adaptive
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python scripts/landing/run.py --headless --device cpu --num-envs 1 --policy checkpoint --checkpoint outputs/landing_v2/recovery_v1/fixed/u001.pth --episodes 8 --seed 2000 --profiles approach_static moving_warm rotating_warm combined_warm --stage-mode learned --state-source sensor_emulated --log-mode train --experiment configs/landing_v2/experiment_recovery_v1.yaml --panel fixed --output-dir outputs/landing_v2/recovery_v1/evaluation/fixed
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py -k technical_stop_marks
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py
