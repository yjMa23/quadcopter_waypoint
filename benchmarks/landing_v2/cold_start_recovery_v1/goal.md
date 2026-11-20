# Goal：修复 v2 CPU 甲板冷启动，重新资格化初始化链路，并恢复冻结海况评估

直接执行本 Goal，完成根因验证、最小修复、逐物理采样资格检查、干净锚点建立及条件满足后的正式评估。

最终研究目标仍是：
面向真实海况下移动船舶甲板的无人机自主降落。

本轮解决的是仿真初始化与因果输入正确性。海况场景仍为工程代理模型，真实状态回放、目标船舶模型与实际 PX4 闭环的状态分别保留。

## 一、工作基线与历史证据

仓库：
/home/wlsea1/quadcopter_waypoint

最新交付工作树：
/home/wlsea1/quadcopter_waypoint-sea-deck-gap-v1

基线提交：
b92495af5043b8877c34146a829432dc54a715cd

创建或复用干净的隔离工作树，建议分支：
fix/landing-v2-cpu-cold-start-v1

实际核对 HEAD、祖先关系和工作树状态。不要仅依赖 worktree 工具返回的 baseRef，不覆盖其他工作树或未提交修改。

优先读取：

- docs/landing_v2/sea_deck_gap_v1.md
- benchmarks/landing_v2/sea_deck_gap_v1/qualification.json
- benchmarks/landing_v2/sea_deck_gap_v1/startup_comparison.json
- benchmarks/landing_v2/sea_deck_gap_v1/recorded/startup_samples.json
- benchmarks/landing_v2/sea_deck_gap_v1/manifest.json
- benchmarks/landing_v2/sea_deck_gap_v1/commands.md
- docs/physics_rate_task_integration_acceptance.md
- docs/landing_v2/reset_consistency_v1.md
- scripts/landing/sea_deck_gap_v1.py
- source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/backends/isaac.py
- source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/observation.py
- source/quadcopter_waypoint/quadcopter_waypoint/utils/deck_kinematic_motion.py
- source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env.py
- 历史 PhysicalDeckAttitude 环境中 flush_changes 的实现位置

历史失败账本、原资格 JSON 和报告保持原样。
为修复后的初始化协议建立新版本和新输出目录，不覆盖旧 FAIL/BLOCKED 记录。

冻结检查点：
support_load_ppo_v1/fixed/u020.pth

SHA-256：
1dc03e8b91227b6ab3c5fe60fbe347363e39e8be18b053c881f815bcd8d34b56

严格核验 checkpoint、模型和 actor RMS 身份。
不修改权重、归一化统计或严格加载规则。

## 二、先验证根因，再做最小修复

当前首要假设：

v2 在场景构造完成后，没有像历史任务那样处理待提交的 USD startup changes，导致首次 CPU 求解时，原生甲板状态覆盖已写入的 episode 初始位姿或首个 kinematic target。

这是待验证假设，不是已完成的根因结论。

执行要求：

1. 对比历史任务与 v2 的完整启动顺序：
   场景创建、sim.reset、原生 view 建立、USD 同步、
   episode pose/target 写入、第一次目标提交、第一次求解。

2. 检验在正确生命周期位置处理待提交 USD 变更的最小方案。
   优先验证历史 flush_changes 先例，不先修改运动生成器、
   ObservationProvider、Supervisor 或控制器。

3. 用已有异常轨迹作为修复前负例。
   若已有证据足够，不为重复展示异常额外运行旧版本。

4. 新增逐拍资格检查必须能够拒绝：
   - 0° 冷启动前两拍的异常；
   - 已保存的旧 h090 冷启动异常；
   即使第四拍恢复正常，也必须判定失败。

5. 验证候选修复是否增加物理 solve、推进时钟或改变其他状态。
   不能把“调用了 flush_changes”本身当成修复通过。

禁止通过以下方式掩盖异常：
- 丢弃前两拍；
- 将异常观测限幅后当作正常输入；
- 用解析轨迹或 command cache 替代原生读回；
- 将旧样本重新标成新鲜样本；
- 延迟开放观测，等待异常自行消失；
- 在运行时反复覆盖原生 pose；
- 调整 stage、Supervisor、成功判据或期限来恢复旧结果。

如果后端确实需要初始化求解，必须先证明必要性，
明确 episode 起点、全部时钟和计费方式，并证明准备阶段
没有提前接近、接触或累计承载。所有实际求解必须入账。

## 三、建立逐 100 Hz 样本的正确性检查

### 3.1 检查位置

在已确认求解完成、原生状态可读取的位置采样。
不得把 pre-step callback 当成 post-solve 结果。

保留现有每个 solved sample 只消费一次的时序。
诊断不得新增控制推进、重复消费或遗漏第四个子步。

必须完整记录 reset 和启动后至少前 0.20 s。
正式运行中也要持续应用关键原生一致性检查，
不能只在启动探针或 policy 边界检查。

### 3.2 原始记录

每拍至少保存：

- 全局 sample ID、episode ID、episode sample ID；
- 实际全局时间、episode 相对时间和 dt；
- 目标 pose；
- 原生甲板 COM pose/twist；
- 原生机体 pose/twist；
- 必要的 SDK 缓存值，单独标注其来源；
- 甲板顶面中心、目标点与机体足点的状态；
- sensor packet 的采样时间、到达时间及来源 sample ID；
- 实际被估计器消费的 packet/sample ID；
- 返回给策略的观测；
- action、参考和实际施加的控制量；
- 初始化、reset、控制阶段的物理推进计数。

日志保存数值副本，不能保留会被后续更新的共享 tensor/view。

### 3.3 正确比较速度

明确区分：

A. 解析轨迹在端点的瞬时导数；
B. 相邻原生 pose 对应的区间速度；
C. PhysX 原生速度读回。

先在同一 COM 和坐标系比较对应量：
v_interval[k] = (p_native[k] - p_native[k-1]) / dt

角速度使用正确的四元数增量和坐标约定，
不能直接对 Euler 角作差。

随后再检查甲板顶面与目标点的 omega×r 映射。
不能混用不同参考点，也不能机械地要求区间速度
等于解析端点瞬时速度。

reset 的 t=0 单独定义；跨 reset 不直接差分。
核对物理相对速度 u_D 与旋转坐标系位置导数的区别。

### 3.4 门限与因果性

优先沿用已登记的：
- native_pose = 1e-5；
- native_twist = 2e-4；
- observation = 1e-5；
- event_s = 0.01；

在新 manifest 中写清每项具体比较量、单位、
四元数符号等价处理和适用范围。
其他容差从原 manifest 继承。
不能根据修复后结果放宽门限。

检查 reset 后不存在上一回合残留：
- packet 或时间戳；
- IMU 差分历史；
- 控制参考与 memory；
- Supervisor 驻留时间；
- evaluator 累计状态。

保持 20 ms 因果延迟。
冷、热轨迹按 episode 相对时间对齐，
同时保留真实全局时间，不通过重标时间戳制造一致。

## 四、修复后的启动资格矩阵

本轮物理资格和正式评估限定为单环境 CPU headless。
保持原设备、依赖版本、0.01/0.04 s 周期和 10 s 期限。

最终候选代码至少覆盖以下五个 profile：

- h090，seed 60000；
- tilt5，seed 60039；
- 0°，seed 62000；
- 45°，seed 62000；
- 90°，seed 62000。

每个 profile 都要作为新进程的第一个实际 episode，
并在另一种 profile 已运行后执行一次跨场景暖 reset。

可采用五条两段序列：
“新进程冷启动 A → 同进程 reset 到 B”，
按循环排列使五个 profile 各得到一次冷启动和一次暖启动。

每个 reset 后的片段独立计为一次探针。
前置片段同样计费，不允许预算外准备回合。

另外覆盖一次同场景暖 reset。
每个短探针最多 1 s，即 25 policy transitions。

同 profile 的冷、暖比较固定：
- seed、波列和初始状态；
- 冻结策略及其初始化；
- 控制和传感配置。

比较前 0.20 s 的原生状态、被消费的观测、
策略动作和参考，不只比较最终能否降落。

正式资格必须绑定同一个最终代码/config hash。
修改初始化代码后，旧候选下的探针不能直接继承为新资格；
按剩余预算判断能否完成最终矩阵，不能清零重新计数。

最先验证已知故障最明显的 0° 冷启动。
若失败，先分析该证据，不继续扩大矩阵。

## 五、重新建立旧运动锚点

旧记录的用途调整为“历史影响对照”：
保留原数值和原 0.01 s 门限，但不要求修复后重现
已确认受启动异常影响的事件时刻。

建立修复后新锚点，共 8 次：

- h090：60000、60001；
- tilt5：60039、60049；
- 每个 seed 分别运行 u020 与 rules。

旧工况仍使用原 motion 路径，保持原任务与控制合同。

首次新锚点标记为 BASELINE_ESTABLISHED，
不能仅凭第一次新输出自证可重复性。

另用独立新进程重复 2 次：
- h090 / 60000 / u020；
- tilt5 / 60039 / u020。

对这两个锚点，比较修复后两次运行的：
- 初始状态及前段输入；
- 事件存在性；
- 终止类别；
- 可比较事件的时间；
- 原生与因果输入检查结果。

沿用已冻结容差。
修复后若某个历史失败变为成功，先依据两次修复后运行
判断一致性，再报告与旧版本的差异，不强迫复现历史失败。

其余 6 个锚点只声明建立了新基准，
不声称都完成了独立重复验证。

新增历史影响说明：
- 明确已经证实受影响的记录；
- 按 worker 首回合与运行顺序核对影响范围；
- 无证据的记录标记 UNKNOWN；
- 不一概宣布全部历史实验有效或无效；
- 不重跑整个历史 192 槽位实验。

## 六、资格通过后自动恢复原正式矩阵

只有以下条件同时成立才启动：

1. 候选修复的根因证据成立；
2. 逐拍原生状态及延迟输入检查通过；
3. 最终代码下冷启动、暖 reset、跨场景检查通过；
4. 新锚点已建立，两项独立重复检查通过；
5. checkpoint/RMS/schema 身份保持一致；
6. 新初始化协议、代码、配置和资格证据已冻结；
7. 剩余预算足够准入。

通过后直接完成原 48 个正式槽位，不再停在“建议下一轮运行”。

继承 b92495a 的场景定义和已序列化波列：
- 0°、45°、90°；
- seeds 62000–62007；
- u020 与 rules；
- 3 × 8 × 2 = 48。

保持波列文件及其 hash、响应参数、缩放规则、
初始条件分布、传感配置、指标和两方法配对条件。

正式结果属于修复后新初始化协议下的共同队列。
不与旧失败资格或旧初始化数据混合统计。

每个场景核验配对指纹。
保留所有策略失败，不为改善结果重试、换 seed 或调参。

原生状态、配对或因果输入检查失败时停止；
若输入正确而策略降落失败，记录为策略结果并继续登记矩阵。

无接触时力指标记为不适用，不能记为 0 用于证明减载。
仍只作工程代理模型下的探索性差距诊断。

## 七、明确跨轮预算

本工作流已消耗，永久保留：
- 4 次尝试；
- 183 policy transitions；
- 734 次物理采样。

本 Goal 新增上限：
- 12 次短启动探针：包含所有修复尝试、资格探针和技术重试；
- 8 次新锚点；
- 2 次独立重复锚点；
- 48 次正式评估。

本 Goal 明确将该工作流的跨轮尝试上限由 60 调整为 74。
旧 manifest 的 60 次上限和实际消耗保持原样，
在新 manifest 中引用旧账本并登记这次预算调整。

跨轮硬上限：
- attempts <= 74；
- policy transitions <= 15,000；
- 所有实际物理采样 <= 64,000。

按每次短探针最多 25 步、完整回合最多 250 步：
183 + 12×25 + 10×250 + 48×250 = 14,983 transitions。

相应核心物理采样：
734 + 12×100 + 58×1000 = 59,934。

初始化、reset 或其他额外实际求解也计入 64,000 上限。
如果准备阶段调用公共 policy step，同样计入 transitions。

以上只是上限，不是必须消费完的额度。
每次启动前做预算准入，不能用剩余额度开展额外调参或搜索。

技术失败仍占尝试和采样预算。
不得通过改目录、重建 manifest 或改 Goal 名称重置计数。
完整回合的技术故障不自动获得替代名额。

PPO、BC、teacher、检查点搜索、海况难度搜索、
stage 专项比较均为 0。

## 八、实现范围与交付

复用现有 sea_deck_gap 入口、账本和复算工具，
只增加本轮必要的初始化修复、逐拍检查及版本化续跑能力。
不重新搭建一套实验框架，不升级共享 Isaac/PhysX 依赖。

建议新增：
- docs/landing_v2/cold_start_recovery_v1.md
- benchmarks/landing_v2/cold_start_recovery_v1/goal.md
- benchmarks/landing_v2/cold_start_recovery_v1/manifest.json
- benchmarks/landing_v2/cold_start_recovery_v1/qualification.json
- benchmarks/landing_v2/cold_start_recovery_v1/anchors.json
- benchmarks/landing_v2/cold_start_recovery_v1/summary.json
- benchmarks/landing_v2/cold_start_recovery_v1/commands.md

保存：
- 修复前已知异常的引用；
- 修复后冷/暖逐拍轨迹；
- 原生状态与因果传播对照图；
- 新锚点及两项重复对照；
- 所有尝试和跨轮预算账本；
- 正式评估结果与配对核验；
- 源码、配置、检查点和工件 hash。

新测试应检出实际观察到的首两拍缺陷及其延迟传播。
只运行受影响的定向检查；已有无关失败如实列出，
不为得到全绿修改历史训练测试或制造缺失权重。

汇总和图必须可由已保存账本重建，
复算验证不重新运行物理实验。

## 九、完成与停止规则

可以报告 GOAL_STATUS=COMPLETE 的条件：

- 冷启动修复及新初始化资格通过；
- 新锚点和指定重复验证完成；
- 原 48 个正式槽位得到有效结果；
- 账本、汇总和复算完整。

策略表现差不阻止有效实验完成。

以下情况停止相应阶段并保留证据：
- 原生启动异常未解决；
- 因果输入或跨历史隔离失败；
- 修复后重复锚点无法解释地不一致；
- 严格身份校验失败；
- 配对、计账或预算门失败。

最终分别报告：
- GOAL_STATUS；
- COLD_START_QUALIFICATION；
- ANCHOR_BASELINE；
- ANCHOR_REPEATABILITY；
- FROZEN_POLICY_DIAGNOSTIC；
- 本轮及跨轮实际消耗。

没有新增独立证据时继续保留：
SCENARIO_EVIDENCE=ENGINEERING_SURROGATE_ONLY
REAL_SEA_SCENARIO_QUALIFICATION=BLOCKED_MODEL_DATA
REAL_REPLAY=BLOCKED_DATA
PX4_CLOSED_LOOP=NOT_RUN
ENGINEERING_VALUE=UNRESOLVED
FINAL_METHOD=NOT_COMPLETE

最终答复提供：
1. 已证明的根因与具体修复；
2. 冷/暖启动逐拍检查结果；
3. 新旧锚点差异及历史影响范围；
4. 若已运行，48 槽位的两方法结果与主要失败阶段；
5. 实际预算、复算命令、工件路径和提交 SHA；
6. 由本轮证据支持的下一轮唯一优先 Goal。

仅提交到本地隔离分支，不推送、不合并。