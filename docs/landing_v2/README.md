# Target-driven Hierarchical Landing v2

当前目标见 [设计](../superpowers/specs/2026-11-10-target-driven-landing-refactor-design.md)；实施采用已定 T0–T9。进展与证据见 [acceptance](acceptance.md)。

旧基线：`archive/reference-loop-v1-ab8505b` → `ab8505b01fda4ee41bc620fbab2c87c947f2ed95`。回退可在独立 checkout 使用此 tag，勿覆盖未提交修改。旧任务和 benchmark 不迁移结果语义。

| 处理 | 原组件 | v2 用途 |
| --- | --- | --- |
| KEEP | utils/physical_deck_attitude_math.py | 可靠四元数/刚体数学 |
| PORT | utils/deck_kinematic_motion.py | 100 Hz target、full-view buffer、native indexed reset |
| PORT | utils/vectorized_px4_like_controller.py | 仿真模型响应近似，非真实 PX4 |
| REPLACE | 七层历史 landing Env/EnvCfg 链 | DirectRLEnv + 组合组件 |
| REPLACE | truth 同时监督与裁判、固定22/42D、旧奖励/期限 | 因果估计、独立评价、schema、内在期限 |
| KEEP | 标准 rl_games PPO、checkpoint/RMS 经验 | 维数自适应的新版本合同 |
| ARCHIVE | Direct/Fixed/ContinuousStage/ReferenceLoop-v1、S7/M2 目标 | 显式历史入口，保留唯一数据与 checkpoint |

真实机体未确认，当前仿真模型标记 `SIM_MODEL_ONLY`。本轮不执行真实硬件输出，不合并、不推送。

Task ID: `Isaac-Quadcopter-ShipLanding-Hierarchical-Direct-v2`. Public interface is `env.reset()/env.step(action)`; explicit registration (`QUADCOPTER_TASK_SET=landing_v2`) avoids importing historical environments. Actor and critic share the schema-generated 39D estimate input. Physics/controller100Hz, policy25Hz. ENU/FLU/wxyz are internal conventions; only PX4 and native target boundaries convert. Deck frame origin is top centre, heading is fixed world ENU east (yaw motion is allowed without a heading-alignment requirement).

```bash
cd /home/wlsea1/quadcopter_waypoint
export TASK_PY=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
export PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint"
export PYTHONNOUSERSITE=1
# On this host only: inherited proxy localhost:7890 was unavailable. Unset for these processes.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY
"$TASK_PY" -m pytest -q tests/landing_v2
"$TASK_PY" scripts/landing/check_runtime.py --headless --device cpu --num-envs 16 --output-dir outputs/landing_v2/new_runtime
"$TASK_PY" scripts/landing/run.py --headless --device cpu --profile rotating_warm --state-source sensor_emulated --policy rules --num-envs 16 --episodes 32 --output-dir outputs/landing_v2/new_rules
"$TASK_PY" scripts/landing/run.py --headless --device cpu --profile combined_warm --policy checkpoint --checkpoint outputs/landing_v2/bc/best_bc.pth --num-envs 1 --episodes 1 --seed 2000 --video --output-dir outputs/landing_v2/new_bc_video
python3 scripts/landing/check_px4.py --mode contract --output-dir outputs/landing_v2/new_px4
```

Outputs refuse overwrite. `run_completed` records execution separately from `agent_success`; failed episodes are valid completed experiments. `--log-mode train` omits substep list/video export, while eval/debug retain causal trace and actual raw/applied references. Per-env quotas prevent first-finisher selection. See [execution checklist](execution_checklist.md) and [acceptance](acceptance.md) for the actual evidence and failures.

Teacher budget correction: the original collector saved256 but continued controlling some quota-complete rows, so at least257 physical attempts occurred. Its dataset/BC results are **not a budget-compliant pilot**. The source collector now parks completed rows in single-episode cohorts; no extra teacher collection was run to repair the evidence. The audit is preserved in `benchmarks/landing_v2/20261111/teacher_budget_audit.json`.
