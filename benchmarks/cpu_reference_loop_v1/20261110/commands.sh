#!/usr/bin/env bash
# Actual CPU evaluation commands; every child summary is checked by the public runner parent.
cd /home/wlsea1/quadcopter_waypoint || exit 1
export TASK_PY=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
export PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
RUN_DIR=benchmarks/cpu_reference_loop_v1/20261110
for n in 1 16; do
  "$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --check-integration --num_envs "$n" --profile static_easy --policy baseline --episodes "$n" --output-dir "$RUN_DIR/integration_final_${n}env" > "$RUN_DIR/integration_final_${n}env.log" 2>&1
  echo "integration $n: $?"
done
for profile in static_easy translation_easy heave_easy mixed_nominal; do
  for seed in 145 146 147; do
    video=()
    if [[ "$profile" == mixed_nominal || "$profile:$seed" == static_easy:145 ]]; then video=(--video); fi
    "$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --profile "$profile" --policy baseline --num_envs 1 --episodes 1 --seed "$seed" "${video[@]}" --output-dir "$RUN_DIR/${profile}_${seed}" > "$RUN_DIR/${profile}_${seed}.log" 2>&1
    echo "$profile $seed: $?"
  done
done
for profile in static_easy translation_easy heave_easy; do
  "$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --profile "$profile" --policy baseline --num_envs 16 --episodes 32 --seed 145 --output-dir "$RUN_DIR/batch_${profile}" > "$RUN_DIR/batch_${profile}.log" 2>&1
  echo "batch $profile: $?"
done
# Rendering reruns after process-local filtering of pre-existing SDK-generated namespace markers.
"$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --profile static_easy --policy baseline --num_envs 1 --episodes 1 --seed 145 --video --output-dir "$RUN_DIR/static_easy_145_video_r5"
for seed in 145 146 147; do
  "$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --profile mixed_nominal --policy baseline --num_envs 1 --episodes 1 --seed "$seed" --video --output-dir "$RUN_DIR/mixed_final_${seed}" > "$RUN_DIR/mixed_final_${seed}.log" 2>&1
  echo "mixed_final $seed: $?"
done
# Bounded official rl_games scratch training: one seed, five updates, both devices explicit.
"$TASK_PY" scripts/rl_games/train.py --headless --device cpu --num_envs 16 --task Isaac-Quadcopter-ShipLanding-Px4ReferenceLoop-Direct-v1 --seed 42 --max_iterations 5 --save_initial_checkpoint "$RUN_DIR/ppo_initial/initial" env.profile=static_easy agent.params.config.device=cpu agent.params.config.device_name=cpu agent.params.config.horizon_length=24 agent.params.config.minibatch_size=384 +agent.params.config.full_experiment_name=cpu_reference_v1_initial agent.params.config.reference_audit_dir="$RUN_DIR/ppo_initial" > "$RUN_DIR/ppo_initial.log" 2>&1
# Exact official output copied into this evidence directory; no historical artifact is replaced.
cp -n logs/rl_games/quadcopter_ship_landing_px4_reference_loop/cpu_reference_v1_initial/nn/last_quadcopter_ship_landing_px4_reference_loop_ep_5_rew_-inf.pth "$RUN_DIR/ppo_initial/updated.pth"
"$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --policy checkpoint --checkpoint "$RUN_DIR/ppo_initial/updated.pth" --profile static_easy --episodes 1 --num_envs 1 --seed 145 --output-dir "$RUN_DIR/checkpoint_load" > "$RUN_DIR/checkpoint_load.log" 2>&1
"$TASK_PY" scripts/rl_games/train.py --headless --device cpu --num_envs 16 --task Isaac-Quadcopter-ShipLanding-Px4ReferenceLoop-Direct-v1 --seed 42 --max_iterations 7 --checkpoint "$RUN_DIR/ppo_initial/updated.pth" env.profile=static_easy agent.params.config.device=cpu agent.params.config.device_name=cpu agent.params.config.horizon_length=24 agent.params.config.minibatch_size=384 +agent.params.config.full_experiment_name=cpu_reference_v1_resume agent.params.config.reference_audit_dir="$RUN_DIR/ppo_resume" > "$RUN_DIR/ppo_resume.log" 2>&1
cp -n logs/rl_games/quadcopter_ship_landing_px4_reference_loop/cpu_reference_v1_resume/nn/last_quadcopter_ship_landing_px4_reference_loop_ep_7_rew_-inf.pth "$RUN_DIR/ppo_resume/updated.pth"
"$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --policy checkpoint --checkpoint "$RUN_DIR/ppo_initial/updated.pth" --profile static_easy --episodes 1 --num_envs 1 --seed 145 --video --output-dir "$RUN_DIR/checkpoint_video" > "$RUN_DIR/checkpoint_video.log" 2>&1
