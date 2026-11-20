# v2 CPU 甲板冷启动恢复与冻结海况诊断

2026-11-20（香港时间）。本轮在单环境、CPU、headless 下运行。物理步长 0.01 s，公开策略周期 0.04 s，回合期限 10 s，传感器延迟 20 ms。场景沿用已有工程代理模型与预登记配对。 [登记与源码散列](../../benchmarks/landing_v2/cold_start_recovery_v2/manifest.json)

## 初始化根因与接触审计

v2 原来在 SDK 构造建立原生 view 后直接创建甲板驱动。延迟提交的 USD 场景变更因而能在首个 CPU 求解把甲板写回 authored pose，下一拍才恢复到运动目标。历史 PhysicalDeckAttitude 使用的 `flush_changes()` 加在 SDK 构造返回后、驱动创建与第一次 episode 写入前。独立 post-solve 回调和 SDK 计数显示该调用增加 0 次求解，调用前后的时钟、刚体状态和关节读回相同。SDK 自带的两次求解发生在 authored 场景，全部入账。启动处机体有约 2.94 mm 自由下落，足点仍高于甲板约 0.142 m。此时任务步数为 0，尚未写入本回合的初始位姿、执行策略或累计承载。公开 reset 建立 episode t=0 并清零速度；该 reset 无求解。 [原顺序、负例及统计范围](cold_start_recovery_v1.md)

上一轮首个完整锚点的技术停止来自自动 reset 接触审计。SDK 先清空力矩阵，再将缓存标记为待刷新。直接访问 `.data` 会重新读入上一求解的接触力。最终候选只读缓存储存，另存上一求解的接触力及其实际样本 ID，并标记为非新鲜。h090 / 60000 / u020 的终止边界原有问题已在实测重现条件下通过。上一求解的 0.277162 N 留在原样本记录，t=0 力矩阵和历史均为零，当前接触力为空。评估器和策略逻辑沿用原路径。 [候选与回归](reset_contact_audit_v1.md) · [锚点逐拍原始记录](../../benchmarks/landing_v2/cold_start_recovery_v2/recorded/anchors/samples.jsonl.gz)

## 逐拍资格与新锚点

0°、45°、90° 使用 seed 62000，h090 使用 60000，tilt5 使用 60039。五个 profile 均有新进程首回合和跨场景暖 reset，另有 0° 同场景暖 reset。11 段均保存 reset 和前 20 个求解样本，六组逐拍冷暖比较均通过。甲板 COM 位移与目标逐值一致，最大四元数最短角差为 4.17×10⁻⁹ rad。原生区间 twist 的最大分量残差为 1.16×10⁻⁶，观测重建最大分量残差为 4.58×10⁻⁷。速度比较用相邻原生 COM 位姿和四元数增量，解析端点导数另存。0° 首两拍 `u_D,x` 为 −0.149975、−0.150304 m/s，第 3、4 拍分别消费第 1、2 拍的 packet，持续以真实时间记录 20 ms 延迟。 [资格账本](../../benchmarks/landing_v2/cold_start_recovery_v2/qualification.json) · [冷暖和因果输入图](../../benchmarks/landing_v2/cold_start_recovery_v2/startup.png)

8 个锚点均有效建立，u020 成功 2/4，rules 成功 4/4。u020 在 tilt5 / 60039 超期，在 tilt5 / 60049 fatal。这两项是策略结果。h090 / 60000 / u020 的首触为 5.20 s、承载确认 5.52 s、保持结束 6.96 s。旧冷启动记录为 5.21 s、5.47 s、6.91 s。其余 7 个锚点的历史对照在已登记容差内。独立进程复跑 h090 / 60000 / u020 与 tilt5 / 60039 / u020，均通过前段输入、事件时刻与终止类别对照。其余 6 个锚点保留为新基准。历史阶段确认 192 个槽位中，首回合 h090 / 60000 / u020 的冷启动异常已证实，其余 191 个完整资格为 `UNKNOWN`。 [新锚点和两项重复](../../benchmarks/landing_v2/cold_start_recovery_v2/anchors.json) · [历史原始影响范围](cold_start_recovery_v1.md#历史影响与因果证据)

## 正式首槽的工件恢复

首个正式槽位 0° / 62000 / u020 的 202 次公开调用全部返回，808 次回合求解和 2 次 SDK 启动求解均已入账。生成终止 JSON、CSV 及完整轨迹后，Isaac Lab 在导出运行配置时无法处理整数波列 seed 键。原始失败账本保留。离线逐拍回放对齐了终止观测、公开动作、原生读回、pose、接触力、成功事件和计费，确认该槽位有效，成功时间为 8.08 s。

导出修复在写入工件时构造配置副本，在该副本上将波列键转换为字符串。Git blob 和 AST 核验确认两次 worker 的物理、因果检查、策略执行与终止逻辑等效。续跑 worker 只接收原登记剩余 47 个槽位，先以留存的 u020 指纹核对已打开配对的 rules 初始条件。新 worker 的两次 SDK 启动求解单独计费。 [源代码等效证明和续跑登记](../../benchmarks/landing_v2/cold_start_recovery_v2/formal_export_resume.json) · [原失败账本](../../benchmarks/landing_v2/cold_start_recovery_v2/recorded/formal/events.jsonl)

## 48 个正式槽位

| 传播角 | 有效配对 | u020 成功 | rules 成功 | u020 未成功 |
| --- | ---: | ---: | ---: | --- |
| 0° | 8/8 | 7/8 | 8/8 | 62003，保持阶段超时 |
| 45° | 8/8 | 7/8 | 8/8 | 62003，保持阶段超时 |
| 90° | 8/8 | 7/8 | 8/8 | 62003，保持阶段超时 |
| 合计 | 24/24 | 21/24 | 24/24 | 3 个共享基础种子的角度槽位 |

24 对的冻结场景、初始状态、运动及传感指纹均一致。48 个回合均触地并确认真实承载。三个 u020 失败都属于共享基础波列 seed 62003。0°、45°、90° 的保持开始时刻分别为 9.14、9.06、9.06 s，届时剩余时间短于 1.0 s。到 10 s 时，连续保持累计分别为 0.87、0.95、0.95 s。对应 rules 完成时刻为 8.70、8.85、8.95 s。u020 首触较同场 rules 晚 1.47、1.13、1.02 s。配对中的延期主要在首触前形成。 [逐对结果](../../benchmarks/landing_v2/cold_start_recovery_v2/summary.json) · [分阶段结果图](../../benchmarks/landing_v2/cold_start_recovery_v2/diagnostic.png)

以 100 Hz 原统计峰值计算，u020 减 rules 的配对接触力峰值差中位数在 0°、45°、90° 分别为 −0.010、+0.143、+0.037 N。24 对中有 10 对 u020 峰值较低。不同角度共享波列 seed，比较按实际配对报告。峰值是工程代理仿真的离散观测，结果仍为探索性差距诊断。 [峰值、足点和跟踪指标](../../benchmarks/landing_v2/cold_start_recovery_v2/summary.json)

## 状态与实耗

| 项目 | 状态 |
| --- | --- |
| `GOAL_STATUS` | `COMPLETE` |
| `COLD_START_QUALIFICATION` | `PASS` |
| `ANCHOR_BASELINE` | `BASELINE_ESTABLISHED` |
| `ANCHOR_REPEATABILITY` | `PASS` |
| `FROZEN_POLICY_DIAGNOSTIC` | `COMPLETE` |

| 计费项 | 本轮 | 累计 | 累计上限 |
| --- | ---: | ---: | ---: |
| 尝试 | 69 | 86 | 86 |
| 短探针 | 11 | 23 | 23 |
| 锚点尝试 | 8 | 9 | 9 |
| 独立重复 | 2 | 2 | 2 |
| 正式槽位 | 48 | 48 | 48 |
| 公开调用 | 11,473 | 11,890 | 15,000 |
| 公开返回 | 11,473 | 11,889 | |
| 物理采样 | 45,912 | 47,594 | 64,000 |
| SDK 启动求解 | 20 | 34 | |

调用与返回的累计差来自 v1 首个锚点的自动 reset 停止。用户追加的预算及原上限都在登记中保留。训练、teacher、搜索与 stage 专项试验均为 0。定向测试共 166 项通过。源代码、检查点、模型、观测 schema、RMS、波列及工件指纹均可在冻结登记和原始账本中核对。物理与因果候选执行提交为 `3aceb8503836db926cc108654a5f8d29cd41ba36`，等效导出续跑提交为 `b402d85a99970522f3855ac62803fd32cb3042f2`。 [复算命令与工件路径](../../benchmarks/landing_v2/cold_start_recovery_v2/commands.md)

`SCENARIO_EVIDENCE=ENGINEERING_SURROGATE_ONLY`，`REAL_SEA_SCENARIO_QUALIFICATION=BLOCKED_MODEL_DATA`，`REAL_REPLAY=BLOCKED_DATA`，`PX4_CLOSED_LOOP=NOT_RUN`，`ENGINEERING_VALUE=UNRESOLVED`，`FINAL_METHOD=NOT_COMPLETE`。

## 下一轮唯一优先 Goal

用冻结的 seed 62003 和其他配对的已保存轨迹定位 u020 的首触前延迟，量化各角度的剩余保持余量，并与同 seed 的 rules 逐拍对照。先验证延迟出现在哪段接近动作及参考传递链路，再据证据决定是否需要控制改动。
