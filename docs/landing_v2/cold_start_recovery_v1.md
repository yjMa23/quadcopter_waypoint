# v2 CPU 甲板冷启动恢复

## 历史影响与因果证据

旧 0° / 62000 探针的第一个 10 ms 求解中，足点到目标的甲板坐标系 x 误差由 reset 值跳变 −0.747422 m，机体 x 基本未动。第 1、2 拍的物理相对速度 `u_D,x` 分别为 −74.993866、+74.690773 m/s，第 4 拍已恢复至 −0.149974 m/s。首个公开步返回的策略观测仍带有 +74.690773 m/s，第 4 拍实际下发前的未限幅 x 速度参考为 +74.993866 m/s。旧 45°、90° 探针从同一 worker 的第 13、25 个任务样本开始，随后的 h090 锚点从第 37 个任务样本开始。 [旧资格记录](../../benchmarks/landing_v2/sea_deck_gap_v1/qualification.json) · [逐拍摘录](../../benchmarks/landing_v2/sea_deck_gap_v1/recorded/startup_samples.json) · [对照图](../../benchmarks/landing_v2/sea_deck_gap_v1/startup.png)

旧阶段确认 worker 的首回合为 h090 / 60000 / u020（旧账本记作 `candidate`）。它与上一轮暖启动对照的 reset 观测、首个动作、前三拍已下发参考与力矩一致。冷启动首拍按场景 authored USD 初始甲板位姿反推的点误差残差为 1.27 µm，前两拍 `u_D,x` 为 −11.112200、+11.313162 m/s。第 4 拍控制参考使用第 1 拍状态，未限幅 x 速度参考为 +11.126691 m/s。随后第 2 拍的速度进入公开步返回的观测，第二个公开动作与暖启动的最大分量差为 0.322463。两个旧对照回合均成功，冷／暖的首触为 5.21／5.20 s，承载确认 5.47／5.52 s，Supervisor 接管 5.50／5.55 s，完成 6.91／6.96 s。历史事件容差保持 0.01 s。 [旧数值对照](../../benchmarks/landing_v2/sea_deck_gap_v1/startup_comparison.json) · [旧锚点原报告](sea_deck_gap_v1.md)

用旧阶段确认的单 worker 启动记录、192 次准入与终止记录和六份原始 trace 交叉核对。每个 episode 首拍 ID 与账本累计公开 transition 数一一对应，共 31,384 个公开 transition。下表是同一 worker 的六段顺序。 [阶段确认登记](../../benchmarks/landing_v2/stage_confirmation_v1/manifest.json) · [阶段确认逐回合账本](../../benchmarks/landing_v2/stage_confirmation_v1/episodes.jsonl.gz)

| 顺序 | 旧方法 | Profile | Seed | 本段首个任务样本 ID |
| ---: | --- | --- | --- | ---: |
| 1 | `candidate` | h090 | 60000–60031 | 1 |
| 2 | `fixed-stage` | h090 | 60000–60031 | 22,681 |
| 3 | `rules` | h090 | 60000–60031 | 41,305 |
| 4 | `candidate` | tilt5 | 60032–60063 | 62,237 |
| 5 | `fixed-stage` | tilt5 | 60032–60063 | 85,065 |
| 6 | `rules` | tilt5 | 60032–60063 | 103,565 |

`candidate / h090 / 60000` 已证实受到冷启动异常及延迟传播影响。其余 191 个回合均为暖启动，首两拍记录的 `u_D` 范数最大约为 0.210013 m/s。旧原始逐拍格式缺少新的原生 COM、目标和 packet 身份字段，这 191 个回合在新资格协议下的状态为 `UNKNOWN`。其余未核对的历史记录也为 `UNKNOWN`。原始启动账本 SHA-256 为 `52f13b6c19d78728eadca8d55ed68c91dd75ae105bc139b1bec86b1957622e5b`，原始运行账本 SHA-256 为 `5d53696a72b17a50560611e7842991683f001e8760f12a8b43f01027280946c2`。两份账本在归档工作树 `quadcopter_waypoint-stage-confirmation/outputs/landing_v2/stage_confirmation_v1/` 下，分别为 `launch.jsonl` 和 `evaluation/events.jsonl`。 [旧正式报告](stage_confirmation_v1.md) · [首回合 trace 散列及样本](../../benchmarks/landing_v2/sea_deck_gap_v1/recorded/startup_samples.json)

跨轮预算继承旧轮的 **4 次尝试、183 个公开 policy transition、734 次原生物理采样**。734 次中，2 次属于 SDK 初始化，732 次属于回合内求解。旧登记的 60 次尝试上限和原始 `FAIL` 资格保留，本轮登记记录跨轮上限调整为 74。 [旧登记](../../benchmarks/landing_v2/sea_deck_gap_v1/manifest.json) · [旧压缩账本](../../benchmarks/landing_v2/sea_deck_gap_v1/recorded/qualification/events.jsonl.gz) · [本轮登记](../../benchmarks/landing_v2/cold_start_recovery_v1/manifest.json)

## v2 初始化修复与逐拍资格

2026-11-20（香港时间）。单环境 CPU headless 的新冷启动资格为 **PASS**。首个完整锚点在终止后的自动 reset 审计中技术中止，8 个新锚点和两项独立重复的完成数均为 0。冻结正式评估未启动，完成数为 0/48。 [逐拍资格](../../benchmarks/landing_v2/cold_start_recovery_v1/qualification.json) · [机器可读汇总](../../benchmarks/landing_v2/cold_start_recovery_v1/summary.json)

历史 PhysicalDeckAttitude 在构造末尾调用 `flush_changes()`。SDK 先创建场景并调用 `sim.reset()`，再建立原生 view 和填充场景缓存。v2 在 SDK 构造返回后直接创建驱动，初始 episode 的 pose 和 target 写入前缺少 USD 同步。旧冷启动首拍回到 USD authored pose，下一拍才恢复，异常随后以原定延迟到达估计器。修复在 SDK 构造返回后、驱动创建和 episode 写入前调用一次 `flush_changes()`。候选复用原运动生成和每拍原生 target 提交。 [历史先例](../physics_rate_task_integration_acceptance.md#最小接入的范围与时间语义) · [v2 构造](../../source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env.py)

每个 worker 的独立 PhysX 求解完成回调和 SDK 索引均记录原有 2 次启动求解。flush 前后 SDK 时钟、任务计数、原生甲板、机体、地面及关节状态逐值相同，新增求解为 0。Episode t=0 位于这 2 次求解之后。探针的公开 reset 无新增求解。姿态按 xyzw 符号等价的最短角差比较。速度按相邻原生 COM 位姿的区间速度比较，并分别保存解析端点导数和 PhysX 读回。顶面、目标与足点速度按 `ω×r` 映射，保留物理相对速度和旋转系位置导数。第 4 个子步由 `_get_dones` 消费，其余子步由下一次控制回调消费已经完成的求解。 [逐拍门限与时钟登记](../../benchmarks/landing_v2/cold_start_recovery_v1/manifest.json)

| Profile | Seed | 冷启动 | 跨场景暖 reset | 同场景暖 reset |
| --- | ---: | --- | --- | --- |
| 0° | 62000 | PASS | PASS | PASS |
| 45° | 62000 | PASS | PASS | |
| 90° | 62000 | PASS | PASS | |
| h090 | 60000 | PASS | PASS | |
| tilt5 | 60039 | PASS | PASS | |

11 段有效证据各包含 reset 和前 20 拍。六组冷暖逐拍对照均通过观测、动作、参考和原生状态门限。所有通过探针的最大甲板原生角差为 4.17×10⁻⁹ rad，COM 位置与目标逐值相同。原生区间 twist 最大分量残差 1.16×10⁻⁶，独立重建观测最大分量残差 4.58×10⁻⁷。0° 首两拍真值 `u_D,x` 分别为 −0.149975、−0.150304 m/s。首两拍继续消费 reset packet，第 3、4 拍分别消费第 1、2 拍 packet，0.04 s 返回观测为 −0.150304 m/s。 [冷暖逐拍图](../../benchmarks/landing_v2/cold_start_recovery_v1/startup.png)

首 worker 的 Kit 退出提前终止了压缩写入。其 0° 冷启动已完整保存 21 行，经离线验证与回调、原公开动作和观测、实时门限残差一致。45° 暖启动缺少原始尾段，按技术尝试计费并在后续 0° 后补测。复核提交仅调整日志关闭和续跑编排，旧 0° 及其余探针采用相同的物理候选 SHA-256 `dc8607c1e18ff9b76f987a3a8405e4e3876e6b2101d1befad111e4affefc1d8e`。该散列绑定全部受测源码、实时检查、工作进程到最后一次求解的代码及冻结配置。两个含日志编排的完整执行提交分别为 `cdedc893be7505e8117324b550aab2df1808bf2e` 和 `b7fa456e07152f0db3c2e459363ed374bbae49f4`。 [原始截断工件](../../benchmarks/landing_v2/cold_start_recovery_v1/recorded/superseded/probe-01/samples.jsonl.gz) · [恢复后的登记](../../benchmarks/landing_v2/cold_start_recovery_v1/manifest.json)

## 锚点技术停止与预算

首个锚点 h090 / 60000 / u020 的 696 个实际回合求解均通过逐拍检查。原生评估器在 6.96 s 置位 success，首触 5.20 s，承载确认 5.52 s。已知受启动异常影响的旧冷记录分别为 6.91 s、5.21 s、5.47 s。自动 reset 的审计在第 174 个公开调用内抛错，实际返回 173 次，这次终止未进入有效锚点账本。 [锚点停止复算](../../benchmarks/landing_v2/cold_start_recovery_v1/anchor_stop.json)

最后求解和自动 reset 的 SDK 样本 ID 同为 698。两个记录的原生接触力均为 0.2771618664 N。reset 时足点到目标的法向间距已为 0.758202 m，估计器接触标志为 false，支撑、卸载与保持计数均归零。Isaac Lab 的 ContactSensor reset 清空 Python 侧力矩阵后把缓存标记为待刷新。审计访问 `sensor.data.force_matrix_w` 触发惰性刷新，把最后一次求解的接触力重新填入缓存。该读取本身影响缓存，因此停在本次技术故障并保留全量账本。 [终止前后原始记录](../../benchmarks/landing_v2/cold_start_recovery_v1/recorded/anchors/samples.jsonl.gz) · [调用和求解账本](../../benchmarks/landing_v2/cold_start_recovery_v1/recorded/anchors/events.jsonl)

| 实际消耗 | 本轮 | 跨轮 |
| --- | ---: | ---: |
| 尝试 | 13 | 17 / 74 |
| 公开调用 | 234 | 417 / 15,000 |
| 物理采样 | 948 | 1,682 / 64,000 |
| SDK 初始化求解 | 12 | 14 |
| 回合内求解 | 936 | 1,668 |

本轮计入 12 次技术探针和一次锚点技术停止。重复锚点、正式评估、训练和搜索均为 0。检查点、模型、观测 schema、actor RMS 和 value RMS 在离线和各实际 worker 中严格一致，固定动作误差为 0。旧记录及统计保持原样。 [精确复算命令与工件](../../benchmarks/landing_v2/cold_start_recovery_v1/commands.md)

## 下一轮唯一优先 Goal

资格化终止后的自动 reset 接触审计。分别验证 reset 的清空缓存和带上一求解 ID 的 PhysX 接触读回，确保 t=0 审计无缓存副作用。在明确的后续预算登记下恢复新锚点和两项重复，再按通过条件恢复冻结正式矩阵。

场景证据仍为 `ENGINEERING_SURROGATE_ONLY`。真实海况场景资格为 `BLOCKED_MODEL_DATA`，真实状态回放为 `BLOCKED_DATA`，PX4 闭环为 `NOT_RUN`，工程价值为 `UNRESOLVED`，最终方法为 `NOT_COMPLETE`。
