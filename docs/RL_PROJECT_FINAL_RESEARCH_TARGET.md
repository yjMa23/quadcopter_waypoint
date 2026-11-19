# 当前 RL 研究目标：真实海况下移动船舶甲板自主降落

更新日期 2026-11-19。

最终目标是在明确的船舶、海况、航行状态和飞行器作业域内，实现真实海况下移动船舶甲板的自主降落。验收证据须覆盖可校准的相对状态估计、接近与首触、持续承载、终端接管，以及在实际控制链和硬件上的执行表现。

## 当前候选方法

Landing v2 采用三维甲板相对接触点速度和连续 stage，配合解析刚体速度补偿、Reference Adapter、Supervisor 和 PX4 速度级低层接口。现有 CPU 仿真通过速度控制 surrogate 执行。是否保留连续 stage 由后续证据决定。2026-11-10 的设计与执行计划记载候选方法的历史演进，验收项及既有结果见 v2 入口。 [v2 设计](superpowers/specs/2026-11-10-target-driven-landing-refactor-design.md) · [T0–T9](superpowers/plans/2026-11-10-target-driven-landing-refactor-plan.md) · [v2 README](landing_v2/README.md) · [分项验收](landing_v2/acceptance.md)

## 本轮范围

在工程代理模型下接入随机甲板运动，以同波列、同初态小规模配对诊断冻结 u020 与规则基线，观察接近、首触、承载、接管与期限差距。保留仿真飞行器、因果观测、控制与裁判合同。JONSWAP 输入和二阶响应参数仅定义本轮工程场景。历史阶段结论继续以其冻结报告为准。 [本轮目标](../benchmarks/landing_v2/sea_deck_gap_v1/goal.md) · [模型来源](../benchmarks/landing_v2/sea_deck_gap_v1/model_sources.json) · [历史 stage 报告](landing_v2/stage_confirmation_v1.md) · [2026-09-12 目标归档](archive/rl_research_target_2026_09_12.md)

本轮状态为资格阻塞。原生 CPU 冷启动的首次求解出现甲板位姿跳变，旧工况锚点时序超出冻结容差。正式配对实验未开始。 [本轮结果](landing_v2/sea_deck_gap_v1.md)

## 作业域与待补证据

| 字段 | 当前状态 | 确定依据 |
| --- | --- | --- |
| 目标船舶、装载、吃水及甲板有效区 | UNKNOWN | 船舶与装载记录、甲板实测几何、参考点及坐标登记 |
| 目标海况及波向范围 | UNKNOWN | 作业要求、同窗口海况实测或可追溯海况数据，包含谱、方向及定义 |
| 航速、航向、操纵状态及其作业范围 | UNKNOWN | 作业要求与同窗口航行日志，注明参考系、速度定义、装载及操纵状态 |
| 目标部署飞行器与作业能力 | UNKNOWN | 指定飞行器的质量、惯量、接触几何、可用推力与控制带宽，以及载荷、接管和作业限制的标定依据 |
| 目标船舶响应与场景资格 | BLOCKED_MODEL_DATA | 覆盖上述工况并附幅相、坐标和来源约定的合格船舶模型、RAO 或实测甲板轨迹 |
| 真实相对状态及承载回放 | BLOCKED_DATA | 带时钟、外参、记录到时、控制历史和独立参考的实采，按现有回放协议重建和评分 |
| 实际 PX4 闭环 | NOT_RUN | 实际 PX4 闭环的执行日志、端到端时序和接管证据 |
| 目标硬件及海上验证 | 待验证 | 实机标定、受控现场试验、限定作业域内的海上记录 |

[实采清单与回放接口](landing_v2/real_state_replay_v1.md#最小实采材料) · [PX4 合同](landing_v2/px4_contract.md)
