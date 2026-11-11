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
