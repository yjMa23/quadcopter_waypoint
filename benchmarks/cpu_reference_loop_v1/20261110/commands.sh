#!/usr/bin/env bash
# Canonical commands executed for this delivery. Replay only with a fresh RUN_DIR and EXPERIMENT_PREFIX.
# Example: RUN_DIR=benchmarks/cpu_reference_loop_v1/reproduction EXPERIMENT_PREFIX=cpu_reference_v1_reproduction bash this_file
cd /home/wlsea1/quadcopter_waypoint || exit 1
export TASK_PY=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
export PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
RUN_DIR=${RUN_DIR:-benchmarks/cpu_reference_loop_v1/20261110}
EXPERIMENT_PREFIX=${EXPERIMENT_PREFIX:-cpu_reference_v1}
if [[ -e "$RUN_DIR" ]]; then echo 'Choose a fresh RUN_DIR; evidence is never overwritten.' >&2; exit 1; fi
mkdir -p "$RUN_DIR"
for n in 1 16; do
  "$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --check-integration --num_envs "$n" --profile translation_easy --policy baseline --episodes "$n" --output-dir "$RUN_DIR/integration_qualified_${n}" > "$RUN_DIR/integration_qualified_${n}.log" 2>&1 || exit 1
done
for profile in static_easy translation_easy heave_easy; do
  for seed in 145 146 147; do
    video=(); destination="$RUN_DIR/${profile}_${seed}"
    if [[ "$profile:$seed" == static_easy:145 ]]; then video=(--video); destination="$RUN_DIR/static_video_final"; fi
    "$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --profile "$profile" --policy baseline --num_envs 1 --episodes 1 --seed "$seed" "${video[@]}" --output-dir "$destination" > "$destination.log" 2>&1 || exit 1
  done
done
for seed in 145 146 147; do
  "$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --profile mixed_nominal --policy baseline --num_envs 1 --episodes 1 --seed "$seed" --video --output-dir "$RUN_DIR/mixed_video_final_${seed}" > "$RUN_DIR/mixed_video_final_${seed}.log" 2>&1
  # Episode failures are retained; startup/runtime errors are never accepted as completed experiments.
  "$TASK_PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert not d.get("runtime_error") and d.get("episodes")==1' "$RUN_DIR/mixed_video_final_${seed}/summary.json" || exit 1
done
for profile in static_easy translation_easy heave_easy; do
  "$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --profile "$profile" --policy baseline --num_envs 16 --episodes 32 --seed 145 --output-dir "$RUN_DIR/batch_${profile}" > "$RUN_DIR/batch_${profile}.log" 2>&1 || exit 1
done
# Only the completed integration/easy gates above authorize bounded training.
"$TASK_PY" scripts/rl_games/train.py --headless --device cpu --num_envs 16 --task Isaac-Quadcopter-ShipLanding-Px4ReferenceLoop-Direct-v1 --seed 42 --max_iterations 5 --save_initial_checkpoint "$RUN_DIR/ppo_initial/initial" env.profile=static_easy agent.params.config.device=cpu agent.params.config.device_name=cpu agent.params.config.horizon_length=24 agent.params.config.minibatch_size=384 +agent.params.config.full_experiment_name="${EXPERIMENT_PREFIX}_initial" agent.params.config.reference_audit_dir="$RUN_DIR/ppo_initial" > "$RUN_DIR/ppo_initial.log" 2>&1
"$TASK_PY" -c 'import json,sys; r=[json.loads(x) for x in open(sys.argv[1])]; assert [x["epoch"] for x in r if x["event"]=="update"]==[1,2,3,4,5]' "$RUN_DIR/ppo_initial/updates.jsonl" || exit 1
CHECKPOINT_ROOT=logs/rl_games/quadcopter_ship_landing_px4_reference_loop
cp "$CHECKPOINT_ROOT/${EXPERIMENT_PREFIX}_initial/nn/last_quadcopter_ship_landing_px4_reference_loop_ep_5_rew_-inf.pth" "$RUN_DIR/ppo_initial/updated.pth" || exit 1
cp "$CHECKPOINT_ROOT/${EXPERIMENT_PREFIX}_initial/nn/last_quadcopter_ship_landing_px4_reference_loop_ep_5_rew_-inf.manifest.json" "$RUN_DIR/ppo_initial/updated.manifest.json" || exit 1
"$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu --policy checkpoint --checkpoint "$RUN_DIR/ppo_initial/updated.pth" --profile static_easy --episodes 1 --num_envs 1 --seed 145 --video --output-dir "$RUN_DIR/checkpoint_video_final" > "$RUN_DIR/checkpoint_video_final.log" 2>&1
"$TASK_PY" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="PASS"' "$RUN_DIR/checkpoint_video_final/checkpoint_load.json" || exit 1
"$TASK_PY" scripts/rl_games/train.py --headless --device cpu --num_envs 16 --task Isaac-Quadcopter-ShipLanding-Px4ReferenceLoop-Direct-v1 --seed 42 --max_iterations 7 --checkpoint "$RUN_DIR/ppo_initial/updated.pth" env.profile=static_easy agent.params.config.device=cpu agent.params.config.device_name=cpu agent.params.config.horizon_length=24 agent.params.config.minibatch_size=384 +agent.params.config.full_experiment_name="${EXPERIMENT_PREFIX}_resume" agent.params.config.reference_audit_dir="$RUN_DIR/ppo_resume" > "$RUN_DIR/ppo_resume.log" 2>&1
"$TASK_PY" -c 'import json,sys; r=[json.loads(x) for x in open(sys.argv[1])]; assert [x["epoch"] for x in r if x["event"]=="update"]==[6,7]; assert [x["epoch"] for x in r if x["event"]=="restored"]==[5]' "$RUN_DIR/ppo_resume/updates.jsonl" || exit 1
cp "$CHECKPOINT_ROOT/${EXPERIMENT_PREFIX}_resume/nn/last_quadcopter_ship_landing_px4_reference_loop_ep_7_rew_-inf.pth" "$RUN_DIR/ppo_resume/updated.pth" || exit 1
cp "$CHECKPOINT_ROOT/${EXPERIMENT_PREFIX}_resume/nn/last_quadcopter_ship_landing_px4_reference_loop_ep_7_rew_-inf.manifest.json" "$RUN_DIR/ppo_resume/updated.manifest.json" || exit 1
# Actual compatibility regression commands; this is legacy GPU semantics only.
for n in 1 16; do
  "$TASK_PY" scripts/rl_games/check_physics_rate_task_integration.py --headless --device cpu --num_envs "$n" --output "$RUN_DIR/legacy_cpu_${n}.json" > "$RUN_DIR/legacy_cpu_${n}.log" 2>&1
done
"$TASK_PY" scripts/rl_games/check_px4_continuous_stage_gpu_smoke.py --headless --device cuda:0 --num_envs 16 --output "$RUN_DIR/legacy_gpu.json" > "$RUN_DIR/legacy_gpu.log" 2>&1
# Do not skip/ignore missing historical inputs; preserve pytest's nonzero result.
"$TASK_PY" -m pytest -q tests --junitxml="$RUN_DIR/final_tests_delivery.xml" > "$RUN_DIR/final_tests_delivery.log" 2>&1

reference_pytest_status=$?
gzip "$RUN_DIR/final_tests_delivery.xml"
exit "$reference_pytest_status"
