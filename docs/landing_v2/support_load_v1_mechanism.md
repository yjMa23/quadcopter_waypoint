# landing_v2 support_load_v1

2026-11-16。单候选控制/估计机制对照；固定 u020、input RMS，teacher/BC/PPO=0。开发面板，不是盲测、正式方法验收或实机成功。

执行与验证：
1. 核对起点与历史基线合同；复用旧 u020 32 回合，记录 manifest/源码/权重指纹。
2. 无 Kit RED/GREEN：低载荷、连续 dwell、掉点/丢失、reset、加载与 Route A 一致性。
3. 冻结代码/配置提交；一次 tests/landing_v2 整体回归。仅 candidate 4 profiles × seeds2000–2007，CPU/N1，deterministic/sensor_emulated/learned stage。复用现有 BudgetLedger，最多64 attempts、16000预留 transitions，每回合250；任何失败不退款、不重试。
4. 汇总逐 seed 新增/丢失/保留成功、deadline 与真实支持/卸载/保持，按预定门槛 GO/NO_GO；提交报告即停止，不合并/推送。

设计冻结：保留39D与四维动作，raw touch及 previous reference 字段含义不变。SUPPORT 仍表示估计支撑阶段，但授权改为更严格的 qualified support；显式版本 `route-a-support-load-v3`，旧模型默认严格拒绝，只有哈希绑定的 evaluation-only parent 声明允许此次对照。权重和RMS不迁移、不另存修改版 checkpoint。

估计：同一个 sample 的 ENU IMU 加速度减去已施加推力/质量及重力模型，投影到该 sample 的甲板法向，单位m/s²。乘已知质量得到模型依赖的法向载荷 proxy（N），减固定0.006N余量才用于资格判定；不是碰撞力真值或统计置信界。离散姿态、IMU差分、质量误差与未建模动力学均可污染残差。仅使用已到达且年龄≤0.03s的有效证据，记录 sample time/age。资格要求 lower>0.02N、足迹内、位置/相对速度/姿态安全；任何不可信样本使连续0.12s计时归零，不把缺测时间补回。

加载：仅足迹内、近接触 |e_z|<0.025m、目标误差<0.12m、相对法向/切向速度<0.25m/s且 actor 原始z动作下降时允许。固定目标0.060×stage N；m=0.0282000024kg时约2.128×stage m/s²。s=.5目标.030N，扣.006N得到.024N；s=1目标.060N，s=0不增加加载。原近静止速度回路承载约m×2.5×(.03+.27s)，故s=.5/1时增加约.651/1.378m/s²法向减推力；额外校正≤2.0×stage m/s²，总加速度≤5m/s²，最终jerk≤8m/s³，倾角≤35°。这是静态余量推导，动态甲板加速度并未被当作已知未来量补偿。

采用前馈目标而非延迟残差闭环积分，避免20ms延迟和接触翻转引起加载追逐。约0.17s可爬升1.38m/s²，再等待真实因果反馈及完整dwell；不延长10s期限。退出门控时请求加载立即为零，实际最终加速度仍受jerk投影平滑回归（短暂尾迹不计作新加载许可）。姿态、Route A acceleration FF、模拟执行器均来自同一个最终specific force；无向下外力、锁定、吸附。

恢复：qualified累计40ms后标记一个已见支撑片段；持续有效证据不合格60ms才计一次丢失。该事件阈值不授予卸载；卸载仍需完整120ms连续qualified。短暂缺测清零dwell但不计接触丢失，持续估计无效120ms失败退出；恢复超过原3次也失败。实际authority与下一拍authority分别记录，abort独立记录并终止失败，绝不作为正常unload。

整体机制（加载、资格、去抖、最终jerk投影）一起评价，未隔离各子项贡献。控制和估计不接收TruthSnapshot或evaluator；truth仅用于原裁判和诊断。原奖励、动力学、安全门槛、.12/.40/1.00s真实支持/卸载/保持均不修改。

唯一候选评价已完成，结果与逐profile对照见 [support_load_v1.md](support_load_v1.md)。

后验诊断：飞行最终加速度最大2.1293m/s²、jerk约8.000054m/s³（float32误差），姿态与specific-force单位方向误差<2e−8；实际推力始终机体+z。4675个qualified样本与同时间戳truth的安全条件无不一致；相对当前truth有52个延迟不一致样本，最长0.02s，未形成错误授权。时间对齐后的qualified载荷proxy误差约−0.000357至+0.000499N，6mN余量仍只属于当前模拟假设，不构成实机误差保证。

本轮只有一次整体回归：85 passed/3 failed，三项失败为历史BC控制合同fixture；显式将原无Kit合成stock测试绑定历史合同后定向3 passed。生产严格校验未更改，无第二次整体运行。人工输入优化器回归并非物理RL学习实验。
