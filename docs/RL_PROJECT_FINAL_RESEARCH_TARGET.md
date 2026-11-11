# 当前 RL 研究目标：Target-driven Hierarchical Landing v2

更新日期：2026-11-11。

面向移动旋转甲板，RL 输出三维甲板相对接触点速度和连续着陆阶段；解析模块负责接触点刚体补偿、完整参考约束与可执行终端协调，复用真实 PX4 速度级低层，最终接入视觉/状态估计自主降落。

当前权威设计为 [v2 设计](superpowers/specs/2026-11-10-target-driven-landing-refactor-design.md)，执行顺序为 [T0–T9](superpowers/plans/2026-11-10-target-driven-landing-refactor-plan.md)。交付入口为 [v2 README](landing_v2/README.md) 与 [分项验收](landing_v2/acceptance.md)。

2026-09-12 的机会选择器定位与 S7/M2 限制仅为历史记录，已原样保存在 [归档](archive/rl_research_target_2026_09_12.md)。不修改另一个 MPC 仓库或历史 benchmark。

本轮范围：组合式 DirectRLEnv 主任务、估计/真值隔离、移动旋转物理、可执行 Route A、公开 baseline、有界 BC/标准 PPO pilot 与尽早 PX4 SITL 预检。视觉实测、HIL 和真实硬件飞行不在本轮范围。规则成功、CPU surrogate 成功、消息测试和真正 PX4 SITL 分开报告；学得策略不足也必须保留为结果。
