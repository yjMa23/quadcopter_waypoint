# 冻结策略随机甲板差距诊断 v1

2026-11-19（香港时间）。资格阶段判定 **FAIL**，48 个正式槽位全部未启动。本轮完成目标对齐、模型来源审计、随机运动接入、定向测试、预登记及冷启动故障的逐样本定位。 [机器可读资格清单](../../benchmarks/landing_v2/sea_deck_gap_v1/qualification.json)

## 状态

| 项目 | 状态 |
| --- | --- |
| GOAL_STATUS | BLOCKED_QUALIFICATION |
| SOFTWARE_DELIVERY | IMPLEMENTED_OFFLINE_CHECKED |
| SCENARIO_EVIDENCE | ENGINEERING_SURROGATE_ONLY |
| REAL_SEA_SCENARIO_QUALIFICATION | BLOCKED_MODEL_DATA |
| FROZEN_POLICY_DIAGNOSTIC | NOT_RUN |
| REAL_REPLAY | BLOCKED_DATA |
| PX4_CLOSED_LOOP | NOT_RUN |
| ENGINEERING_VALUE | UNRESOLVED |
| FINAL_METHOD | NOT_COMPLETE |

## 场景和证据边界

基线 v2 的 `DeckTrajectory` 独立采样正弦运动。旧 Sea-State 任务使用 JONSWAP 波列、二阶船体响应、解析导数和逐自由度 envelope 缩放，随机分支按旧任务的 policy 周期写位姿。本轮 v2 的三个新 profile 复用波谱及响应纯函数，经原 CPU 驱动以 100 Hz 提交运动目标。旧运动 profile 继续走 `DeckTrajectory`。 [模型来源、调用链和公开模型登记](../../benchmarks/landing_v2/sea_deck_gap_v1/model_sources.json)

三个 cell 共享 seed 62000–62007 的 8 份显式序列化波列。0°、45°、90° 是从平均船体 +x 朝 +y 的传播方位角，作用于时域代理模型的横摇和纵摇投影。模型含波浪升沉、横摇、纵摇，世界 +x 匀速 0.15 m/s 和固定零艏摇，目标点相对甲板顶面中心为 `[0.04, −0.03]` m。模型没有 encounter-frequency 修正、风、船体绕流和实采传感器误差。液动力模型、指定船舶与作业域、目标飞行器等效性及实采轨迹证据仍有缺口。MSS 的 S175 和 Otter 零航速 RAO 已登记来源及限制，本轮只使用仓库已有工程代理。 [当前最终目标](../RL_PROJECT_FINAL_RESEARCH_TARGET.md) · [预登记与逐场景统计](../../benchmarks/landing_v2/sea_deck_gap_v1/manifest.json) · [MSS](https://www.fossen.biz/MSS/) · [Orcina RAO 约定](https://www.orcina.com/webhelp/OrcaFlex/Content/html/Vesseltypes,RAOs.htm)

5 份基础波列触发升沉 envelope，最小缩放因子为 0.728。同一波列在三个方向的升沉缩放一致，横摇和纵摇缩放均为 1。24 个解析场景的最小采样甲板净空为 0.184 m，相邻命令位姿的最大 COM 位移为 1.956 mm、最大转角为 0.912 mrad，每个统计间隔为 0.01 s。原生甲板启动状态由独立的求解样本检验。

## 原生资格与锚点

离线定向测试 144 项通过。单环境 CPU headless worker 验证 39D 观测、4D action 合同、20 ms 因果传感延迟、无额外噪声、10 s 期限、0.01/0.04 s 周期、全量模型及 actor/value RMS 身份。实际 Isaac Lab 为 `37ddf626871758333d6ed89cf64ad702aef127d0`，Isaac Sim 5.1.0.0，Python 3.11.15。原生 CPU GPU-dynamics 和 suppress-readback 标志均关闭。进程退出码为 0，资格完成标记为 false。 [定向测试与源码散列](../../benchmarks/landing_v2/sea_deck_gap_v1/directed_tests.json) · [原生运行标记](../../benchmarks/landing_v2/sea_deck_gap_v1/recorded/qualification/completion.json)

三个技术探针只在每个 0.04 s 公开步结束检查原生位姿与速度，因而留下了三个局部 PASS 标记。逐个检查保存的 0.01 s 原始样本后，0° 冷启动的第一拍相对 x 位置较 reset 跳变 −0.7474 m，水平相对速度为 −74.99 m/s，第二拍为 +74.69 m/s，第三拍回到约 −0.15 m/s。同期机体 x 没有移动，反推目标点与场景 USD 初始未倾斜甲板吻合。首步末端返回的延迟观测仍带 +74.69 m/s，第四个样本的未限幅 x 参考达到 +74.99 m/s。后续两个探针均运行在同一已推进的 worker 中。 [原始样本与完整轨迹索引](../../benchmarks/landing_v2/sea_deck_gap_v1/recorded/startup_samples.json) · [首八个求解样本](../../benchmarks/landing_v2/sea_deck_gap_v1/startup.png)

第一个锚点 h090 / 60000 / u020 的原始 reset 指纹条件、39D 初始观测、首动作和前三个求解的已下发参考和力矩与历史一致。旧账本对应的冷启动轨迹在第一拍也落到 USD 初始甲板目标，前两拍相对速度约为 −11.11、+11.31 m/s。本轮锚点在三个探针的 36 个求解后启动，前两拍约为 −0.021 m/s。第四拍参考已因延迟观测分离，第二次公开动作最大分量差为 0.3225。历史任务文档记录了相同类别的 CPU kinematic target 启动覆盖，并在旧任务中使用了初始化前 flush。当前数据定位到原生启动和延迟传播环节，v2 修复效果仍待冷启动实验。 [逐样本数值](../../benchmarks/landing_v2/sea_deck_gap_v1/startup_comparison.json) · [既有 CPU 启动记录](../physics_rate_task_integration_acceptance.md#最小接入的范围与时间语义)

| h090 / 60000 / u020 | 冻结旧账本 | 本轮 |
| --- | ---: | ---: |
| 终止判定 | success | success |
| 首触（s） | 5.21 | 5.20 |
| 估计首触（s） | 5.23 | 5.22 |
| 首次 qualified support（s） | NOT_AVAILABLE（冻结逐回合账本） | 5.24 |
| 持续承载确认（s） | 5.47 | 5.52 |
| Supervisor 接管（s） | 5.50 | 5.55 |
| 完成（s） | 6.91 | 6.96 |
| 公开 transition | 173 | 174 |

首触在 0.01 s 容差内。持续承载、接管、卸载和完成等时序相差 0.05 s，未通过资格。阻塞后其余 7 个锚点未执行。保留门限和旧报告原文。锚点本轮峰值 0.737 N，仅为 0.01 s 离散样本中的原统计峰值。 [冻结锚点预期及容差](../../benchmarks/landing_v2/sea_deck_gap_v1/manifest.json)

## 正式结果和预算

| 传播角 | 严格配对数 | u020 | rules | 主要策略失败阶段 |
| --- | ---: | --- | --- | --- |
| 0° | 0/8 | NOT_RUN | NOT_RUN | 无正式证据 |
| 45° | 0/8 | NOT_RUN | NOT_RUN | 无正式证据 |
| 90° | 0/8 | NOT_RUN | NOT_RUN | 无正式证据 |

已观测瓶颈发生在接近阶段前的场景初始化和首次因果状态输入。两个方法在新场景的接近、首触、承载和接管表现均无正式数据。 [按槽位账本与汇总](../../benchmarks/landing_v2/sea_deck_gap_v1/summary.json)

实际共 4/60 次尝试。3/4 次技术探针使用 9 个公开 transition 和 36 个求解，1/8 个锚点使用 174 个公开 transition 和 696 个求解，另有 Kit 初始化的 2 个原生求解。实际为 183/15,000 个公开 transition、734/64,000 次物理采样。技术重试、额外 smoke、训练、BC、teacher、检查点搜索和 stage 专项比较均为 0。完整测试目录的旁检出现项目既有的 9 个失败，涉及隔离树无历史训练权重及旧 `envelope_v1` mock，定向资格套件排除了两份训练测试文件。 [既有全目录失败记录](reset_consistency_v1.md) · [资格清单](../../benchmarks/landing_v2/sea_deck_gap_v1/qualification.json)

检查点为 `support_load_ppo_v1/fixed/u020.pth`，SHA-256 为 `1dc03e8b91227b6ab3c5fe60fbe347363e39e8be18b053c881f815bcd8d34b56`，模型与 RMS 合并散列为 `b8b1bcd8deac42d72d64605e184316ed3fdb570e497ccca1ce2768df95c9fe77`，actor RMS 为 `70cb20353f6f6d7762c0eda140ca14e027a83a20aa7cec73331f2ff4f3c7a1d7`。离线及实际 CPU 环境严格加载一致，固定动作探针误差为 0。执行源码提交为 `5a016143a105539683185b3783eb0d2a28021912`，登记提交为 `e0b09273ac42578fbb2b89a0ae20d4657c731500`。 [工件位置、散列与复算命令](../../benchmarks/landing_v2/sea_deck_gap_v1/commands.md)

## 下一轮唯一优先 Goal

修复并资格化 v2 CPU 甲板冷启动的首两次 100 Hz 原生求解和因果输入。验证既有 USD 初始化 flush 在 v2 的适用性，在冷进程和暖 reset 的第 1、2 拍分别核查原生位姿、区间速度与延迟观测，再用同一初始化规程建立干净的旧运动锚点。 [已知启动修复先例](../physics_rate_task_integration_acceptance.md#最小接入的范围与时间语义)
