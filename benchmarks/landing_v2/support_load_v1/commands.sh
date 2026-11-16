# Execution record, not a rerun instruction. The physical protocol is CLOSED.
cd /home/wlsea1/quadcopter_waypoint || exit 1
export PYTHONNOUSERSITE=1
export PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY

# No-Kit commands actually executed during implementation; raw XML was subsequently
# moved from benchmarks/landing_v2/support_load_v1 into ignored outputs/.../validation.
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_support_load.py --junitxml=benchmarks/landing_v2/support_load_v1/red.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_support_load.py --junitxml=benchmarks/landing_v2/support_load_v1/green.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_support_load.py -k protocol --junitxml=benchmarks/landing_v2/support_load_v1/admission_red.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_support_load.py tests/landing_v2/test_reference.py tests/landing_v2/test_state_sources.py tests/landing_v2/test_lifecycle.py --junitxml=benchmarks/landing_v2/support_load_v1/targeted_green.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_support_load.py -k 'invalid_load or indexed_provider' --junitxml=benchmarks/landing_v2/support_load_v1/reset_red.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_support_load.py -k 'loading_exits or old_queued' --junitxml=benchmarks/landing_v2/support_load_v1/queue_red.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_support_load.py -k old_queued --junitxml=benchmarks/landing_v2/support_load_v1/equal_stamp_red.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_support_load.py --junitxml=benchmarks/landing_v2/support_load_v1/targeted.xml
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_support_load.py -k executed_authority --junitxml=benchmarks/landing_v2/support_load_v1/authority.xml
# Sole whole landing_v2 regression: 85 passed, 3 archived-contract fixture failures.
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2 --junitxml=benchmarks/landing_v2/support_load_v1/regression.xml
# Only the three failures rerun after local legacy-contract fixture correction: 3 passed.
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -m pytest -q tests/landing_v2/test_training.py -k 'real_stock_runner_fixed or constructing_bc or target_stock_forward' --junitxml=benchmarks/landing_v2/support_load_v1/legacy_fixture_green.xml

# Code/config freeze: e1c5f8b7a0b66c6e676920290acd986d33fe77c8.
# Offline preflight: exact actor/RMS, baseline contracts and zero physical/optimizer steps.
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python -c 'from quadcopter_waypoint.landing_v2.learning_guard import prepare_support,load_protocol; prepare_support(load_protocol("configs/landing_v2/experiment_support_load_v1.yaml"))'

# The sole physical launch. CPU physics / N1, deterministic u020 / learned stage.
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python scripts/landing/run.py --headless --device cpu --num-envs 1 --policy checkpoint --checkpoint outputs/landing_v2/target_progress_v1/fixed/u020.pth --episodes 8 --seed 2000 --profiles approach_static moving_warm rotating_warm combined_warm --stage-mode learned --state-source sensor_emulated --log-mode eval --experiment configs/landing_v2/experiment_support_load_v1.yaml --panel candidate --output-dir outputs/landing_v2/support_load_v1/evaluation/candidate > outputs/landing_v2/support_load_v1/candidate.log 2>&1

# Offline reporting only; no new physics, optimizer or admission.
python3 benchmarks/landing_v2/support_load_v1/analyze.py > outputs/landing_v2/support_load_v1/analysis.log 2>&1
