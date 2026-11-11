# Target-driven Hierarchical Landing v2

本轮新主线已实现，**最终方法未完成**：真实移动旋转规则着陆可执行，四个PPO pilot的正式结果均0/32；教师采集预算违规（保留256、实际至少257），BC结果仅探索性。完整状态、失败、预算、checkpoint、命令与视频见[验收报告](acceptance.md)和[执行清单](execution_checklist.md)。

权威设计：[2026-11-10设计](../superpowers/specs/2026-11-10-target-driven-landing-refactor-design.md)；执行采用原T0–T9。旧目标原样归档，未修改旧benchmark。旧基线tag `archive/reference-loop-v1-ab8505b` 指向 `ab8505b01fda4ee41bc620fbab2c87c947f2ed95`。

新任务ID：`Isaac-Quadcopter-ShipLanding-Hierarchical-Direct-v2`。Env/Cfg直接继承SDK基类，以组件组合；不实例化旧Env。`QUADCOPTER_TASK_SET=landing_v2`选择单一注册，训练无需导入历史诊断。

```mermaid
flowchart LR
  S[SensorPacket] --> E[StateEstimate]
  E --> O[39D schema encoder]
  O --> A[RL: relative velocity + stage]
  A --> R[Point compensation and constrained reference]
  E --> R
  E --> U[Estimate-only supervisor]
  R --> C[Feasible acceleration / thrust direction]
  U --> B[CPU surrogate executor]
  C --> B
  B --> P[Physics]
  P --> T[TruthSnapshot]
  T --> V[Evaluator and reward]
  C -. Route A contract .-> X[PX4 SITL: NOT_RUN]
```

W=ENU、B=FLU、D为甲板top-centre，内部wxyz。b是本仿真的root-link actor origin；c为偏心目标，f为固定foot proxy。动作是foot对c的物理相对速度与连续s，不是候选选择器或wrench。观测维数由[字段schema](../../configs/landing_v2/obs_schema_v2.json)生成；100Hz物理/控制，25Hz策略，10s内在期限。heading固定ENU east，甲板yaw运动不强制船艏对齐。

| 处理 | 原组件 | 当前用途 |
| --- | --- | --- |
| KEEP | physical_deck_attitude_math.py | 四元数与刚体数学 |
| PORT | deck_kinematic_motion.py | 100Hz targets/full-view buffer/native indexed reset |
| PORT | vectorized_px4_like_controller.py | SIM_MODEL_ONLY低层响应，非真实PX4 |
| REPLACE | 七层Env/EnvCfg、truth同时接管裁判、固定22/42D、旧reward/deadline | 独立组件、因果估计、39D schema、新版奖励和finite horizon |
| KEEP | 标准rl_games PPO、checkpoint/RMS | 新语义版本及保存恢复 |
| ARCHIVE | Direct/Fixed/ContinuousStage/ReferenceLoop-v1、S7/M2 | 历史入口与唯一资产保留；旧结构测试归legacy/full job |

直接复评，无需新采集或重训：

```bash
cd /home/wlsea1/quadcopter_waypoint
export TASK_PY=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
export PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint"
export PYTHONNOUSERSITE=1
# 此主机继承的localhost:7890代理不可用；仅在当前进程环境移除。
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY
"$TASK_PY" -m pytest -q tests/landing_v2
"$TASK_PY" scripts/landing/check_runtime.py --headless --device cpu --num-envs 16 --output-dir outputs/landing_v2/new_runtime
"$TASK_PY" scripts/landing/run.py --headless --device cpu --profile rotating_warm --state-source sensor_emulated --policy rules --num-envs 16 --episodes 32 --output-dir outputs/landing_v2/new_rules
"$TASK_PY" scripts/landing/run.py --headless --device cpu --profile rotating_warm --policy checkpoint --checkpoint outputs/landing_v2/bc/best_bc.pth --num-envs 1 --episodes 1 --seed 2006 --video --output-dir outputs/landing_v2/new_bc_video
python3 scripts/landing/check_px4.py --mode contract --output-dir outputs/landing_v2/new_px4
```

已有summary拒绝覆盖。统一`run.py`支持rules/fixed_stage/checkpoint、`--stage-mode fixed`及多checkpoint公平对照；全部经公开env.step。`run_completed`与`agent_success`分列；`--log-mode train`保留回合指标，关闭逐子步列表/视频，eval/debug保存压缩trace。失败回合、早接管和任务期限都保留。

学习入口为`collect_teacher.py`、`train_bc.py`、`train.py`，配置冻结于`configs/landing_v2/`。本轮预算已用尽；[历史实执行命令](../../benchmarks/landing_v2/20261111/commands.sh)仅作复现记录，不自动再次执行。原teacher.pt与五个真实checkpoint在ignored outputs，hash见[清单](../../benchmarks/landing_v2/20261111/checkpoints.json)。历史训练存在已披露的实现缺陷，当前源码修复后没有追加学习。

真实视觉、PX4 SITL/终端接管和新版GPU物理未通过资格化。Crazyflie只是当前仿真模型，非用户实机；本轮未操作真实硬件、不升级共享环境、不合并、不推送。
