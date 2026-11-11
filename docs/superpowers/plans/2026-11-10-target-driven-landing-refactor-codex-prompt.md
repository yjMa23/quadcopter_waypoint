# Codex 执行 Prompt：面向最终目标重构分层 RL 着陆主线

请直接在 `/home/wlsea1/quadcopter_waypoint` 执行结构性重构。先完整阅读：

1. `docs/superpowers/specs/2026-11-10-target-driven-landing-refactor-design.md`
2. `docs/superpowers/plans/2026-11-10-target-driven-landing-refactor-plan.md`

这两份文档给出了设计、文件、接口、测试、运行预算和交付标准。不要另写一份替代计划后停止，不要要求用户再次选择已经确定的架构。

## 最终目标不得再偏移

面向移动旋转甲板，RL 输出三维甲板相对速度与连续着陆阶段；解析层处理接触点刚体补偿、参考约束和可执行终端协调，复用真实 PX4 低层，最终接入视觉/估计信息并验证自主降落。

不是 feasible-opportunity selector，不是只让静止平台 BC 成功，也不是以测试数量代替学得策略与部署证据。

## 现场与分支

已知基线是 `feat/cpu-reference-landing-loop` / `ab8505b`，执行前检查实际 HEAD、工作区和适用 AGENTS.md。
本次三份设计/计划/Prompt是预期未提交文档；保留其他用户改动，不 hard reset、不强制checkout、不自动stash。
按计划从当前可追溯基线创建/复用 `refactor/target-driven-hierarchical-landing-v2`，并冻结旧v1的本地引用。不合并、不推送。

## 按 T0～T9 连续实施

T0：归档旧目标与旧基线，更新当前RL研究目标，明确保留/移植/替换/归档清单。
T1：先做真实PX4接口小试验与合同检查，优先速度级Route A；区分实际SITL、纯消息测试和surrogate。
T2：统一目标接触点、机体底部点、速度含义、坐标系、动作与观测schema；不再硬编码22/42维。
T3：分开控制用StateEstimate与评价TruthSnapshot；策略和接管不得读取物理接触真值或未来轨迹。
T4：移植已验证的CPU物理频率driver和native reset，加入移动、roll/pitch/yaw与偏心目标场景。
T5：实现可执行参考与终端协调，不能重新打开任意姿态SLERP后宣称冲突解决。
T6：新任务直接继承DirectRLEnv/DirectRLEnvCfg，以组件组合，不依赖旧七层Env继承链。
T7：独立奖励、估计接管与真值评价；建立公开动作接口的规则和固定阶段基线、统一run/eval入口。
T8：在冻结任务上执行移动/旋转学习pilot，包含从零PPO和新版BC初始化PPO，不停留在静止BC。
T9：一次全量复核、清理当前主线、保留历史复现、分阶段提交并交付实际结果。

## 关键规则

- 新主任务ID：`Isaac-Quadcopter-ShipLanding-Hierarchical-Direct-v2`。
- 复用可靠数学、CPU驱动/reset、标准rl_games，不重写PPO或更换引擎。
- 不从旧任务继承隐含reward/reset/control逻辑；不让runner手动调用私有物理循环、覆盖姿态参考或注入robot状态。
- 新版允许重新设计奖励、参考协调与任务语义；旧benchmark保持原定义，不能以历史诊断禁令阻止必要重构。
- 接管控制只用估计，评价使用真值；接触假阳性、错误卸载和随后失接触必须能被判失败。
- 物理时间与last-substep/auto-reset必须正确；新10秒deadline是任务内在终止，输入含剩余时间，bootstrap规则随之处理。
- 观测维数由字段schema生成；旧checkpoint维数/动作/物理合同不兼容时明确拒绝。不得把旧推力动作teacher用于新速度动作。
- 真正PX4速度级控制、终端姿态模式和直接wrench不是同一接口；保持唯一控制权，保留模式/单位/坐标验证。Route B仅在计划规定的反证条件成立后作为独立配置。
- 真实机型参数未确认就标SIM_MODEL_ONLY，不把Crazyflie当作用户实机。
- debug/train/eval日志分离，不在训练每个物理步导出全量Python列表与视频。

## 预算与不可混淆的结论

按设计冻结训练/验证场景。教师采集最多256个完整尝试，BC最多30epochs。
PPO scratch与BC-init各2个训练seed，每个最多500updates；N=16、H=24，总在线交互上限768000。
每100updates验证；静止阶段不超过首次预算20%，后续必须包含移动/旋转。失败重试计入预算，不自动无界续训。
不能通过放宽成功定义、延长deadline、删除失败seed或隐藏接管获得“学会”。预算结束仍不足就交付真实学习曲线和失效环节，不把算法结论伪造成工程PASS。

## 外部依赖与执行边界

已有ROS Humble和docker的路径线索见设计。先发现/复用已授权环境；不升级共享环境、不system安装、不猜旧主机地址。
PX4 SITL不可用时交付明确缺件、消息合同及可运行检查入口，继续其余CPU任务；deployment标NOT_RUN，不能用mock冒充。
历史checkpoint缺失单独报告，不阻塞新任务从零训练。新版GPU资格化单独报告，不冒充已完成，也不让它阻塞CPU主线。
真实飞行、实机解锁、串口/网络真实飞控、电机输出不在授权内；本轮仅运行显式识别的本地SITL端点。

## 开发与交付方式

每项按“复现/失败行为测试→最小实现→定向验证→提交”推进。普通bug在本轮修复，不再仅加fail-fast、写BLOCKED然后等待下一次提示。
同一时刻只运行必要仿真实验，不杀其他项目进程，不反复重跑所有历史矩阵。小型实现决策自行记录，不频繁要求用户确认。

最终交付：新主任务、规则/学习统一入口、实际运行命令、配置与hash、逐episode结果、成功和失败视频、checkpoint、分阶段提交和工作区状态。
验收分别报告 architecture / CPU physics-reset / state-source / control-feasibility / baseline / learned-policy / PX4-SITL / GPU / legacy-assets。
核心文档为 `docs/landing_v2/README.md` 和 `docs/landing_v2/acceptance.md`，不再创建无限Diagnosis-N文档。

完成本轮后停止；不自动合并、不推送，不自行扩大到实机、大规模训练或完整论文统计实验。
