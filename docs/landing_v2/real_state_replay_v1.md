# 真实相对状态与承载离线回放

[本轮 Goal](../../benchmarks/landing_v2/real_state_replay_v1/goal.md) · [冻结实验](stage_confirmation_v1.md) · [PX4 合同](px4_contract.md)

本轮由冻结提交 `7b633dc65ec20d74c32d81bb2656f9869fe482f1` 建立独立工作树。保留原几何、39D 字段、接触阈值与 Supervisor 判据。SYNTHETIC 合成验证和 REAL 实采验收分别列帐。

## 预登记输入合同

单一 UTF-8 JSONL 输入及一份 JSON manifest。manifest 绑定输入 SHA-256，登记设备来源、字段映射、校准依据、时钟与各完整序列的用途。每个序列或 reset 段有自己的 ID。校准和评价以独立采集 ID 划分。无法独立划分的单次实采记为 exploratory。每个序列独立重建 provider、对齐缓存和 Supervisor。

- 决策与到达时间采用同一记录器单调时钟，整数 ns。每个采样域使用已测常量偏移映射到该时钟，保留映射依据和误差上界。只有已到达事件可以进入决策。文件行顺序仅用于同到达时刻的平局处理。文件终点和真值标签从不参与估计。
- body、deck 从同一名义物理时间配对。不同域的相对误差上界必须满足预登记同步限值。同域恒定偏移共同抵消。无插值、外推或补帧。对齐失败时只允许持有之前真实配对的样本，在其原始年龄上过期。
- 内部 W=ENU、B=FLU、D 原点为顶面中心。记录的 pose/twist 必须同点。固定外参同时校正坐标轴、姿态和参考点，点速度需校正角速度杆臂。足点和目标点运动继续交给现有 geometry。IMU 比力经去偏置、旋转、加重力及参考点杆臂修正转为机体参考点的线加速度。
- 位姿包使用最旧的位姿采样时间下界，包到达取本次使用的最晚到达时间。载荷还须与同一物理时刻的 IMU 匹配，并具备覆盖其支持区间且已记录的实际施力证据。对每次决策以最旧的参与证据检查载荷年龄。位姿 120 ms、载荷 30 ms。缺少载荷时送入仅位姿包，保留缺失诊断。
- Supervisor 按决策物理时差推进。在相邻合格决策中只按新增且连续的物理样本时间计承载，长间隔或证据中途过期切断连续性。冻结 dwell 为 120 ms。每次 reset 重新计时。
- 控制历史采用实际记录的同决策快照并要求有初始化证据。remaining_s 来自预先登记的任务起点和 10 s 期限。缺少任一字段时输出带 null 的逐字段证据。完整行才输出 actor 输入。无影子执行。
- 只按明确的决策时间计分母。报告各源有样本时的年龄、延迟以及中位数、P95 和最大值，位姿/载荷有效决策比例，对齐失败和最长连续失效。独立参考保留事件时间区间。无参考的误报等指标为 UNAVAILABLE。实机运动学和承载验收须有独立参考与具有实物来源的工程阈值。

## 执行及验证计划

1. 以指定提交建立工作树并冻结 Goal、清单和合成输入。以 Git、SHA-256 和基线定向测试核对。
2. 先构造失败用例，再实现规范化读入、因果对齐、坐标和载荷适配、39D 与独立 Supervisor 诊断。通过解析题、未来变更、缺失和 reset 测试验证。
3. 用 CPU 命令完成可复运行的读写、汇总和图。复跑并比较工件，记录真实验收缺口和最小采集材料。仅进行本地提交。

### JSONL 字段

示例及冻结 SHA-256 在 [manifest](../../tests/landing_v2/fixtures/offline_replay_v1/manifest.json) 和 [JSONL](../../tests/landing_v2/fixtures/offline_replay_v1/synthetic.jsonl)。每行一个 JSON 对象。顶层 `kind` 选择下表类型，`segment` 选择 manifest 中的完整序列或 reset 段。源行另外统一包含该源的原始 `sample_ns` 和在记录器时钟中的 `arrival_ns`。缺失的数值用 `null` 或省略该样本行表达。缺失到达时间或时钟映射会被拒绝，理由随错误输出。

| kind | 数据字段与语义 |
| --- | --- |
| `body`、`deck` | `p_m`、`v_mps`、`omega_rps` 为三向量，`q` 为四元数。manifest 声明 ENU/NED、四元数顺序及方向、速度和角速度使用的世界或局部轴。两种速度都须属于同一 pose 参考点。 |
| `imu` | `acc_i_mps2` 为 IMU 轴下瞬时比力或线加速度，`start_ns` 至 `sample_ns` 是须由实际执行证据覆盖的支持区间。非零参考点杆臂同时要求 `alpha_b_rps2` 为该时刻机体 FLU 角加速度。存在平均、积分或异步滤波的来源须先提供可追溯的因果归一化和对齐依据。 |
| `actuator` | `sample_ns` 至 `end_ns` 为经记录确认的实际施力有效区间，`force_b_n` 为机体 FLU 下的模型合力，`execution_id` 指向实际执行记录。v1 要求单个区间完整覆盖本次 IMU 支持区间。设定值缺乏实物推力转换时该路留空。 |
| `memory` | `previous_v_w`、`previous_a_w`、`stage` 与 `supervisor` 为实际参考记忆、内部限速后的 stage 和状态枚举 0–3。必须记录任务起点的初始化及目标决策时刻的可用值，并登记内存和记录管线来源。 |
| `decision` | `time_ns` 为记录器时间。回放只在这些决策时刻推进，重复决策时刻合并。记录实际的估计/监督决策调度。 |
| `reference` | `event` 为 `first_touch` 或 `sustained_support` 时，`interval_ns` 为记录器时钟中的参考事件区间。 `relative_state` 带同物理时刻的 `time_ns`，以及可独立获得的 `e_d_m`、`u_d_mps`、`relative_q_wxyz`。按参考类型记录定义、时间分辨率及所提供量的不确定度。 |

`q_sr_wxyz` 把规范参考坐标系 R 的向量旋转到源坐标系 S，`r_sr_m` 是从 S 参考点到规范参考点的位移，在 S 中表示。机体 R 为 FLU，甲板 R 在顶面中心。该外参可表达 FRD 机体、相机 optical 或甲板标记轴，另需相机内参及位姿解算来源支撑上游数据。IMU 使用 `q_bi_wxyz` 从 I 旋转至 B，先在 I 中去偏再旋转，以 `r_bi_m` 消除切向和向心加速度。比力须加 W 重力。预测加速度用同历元施力在 W 的投影除以实物质量，再加重力。

位姿时效基于匹配源的最早可能样本，载荷时效基于两侧位姿、IMU 支持区间与施力区间的最早可能证据。只接受整段内有界的常量偏移映射。时钟漂移或重启需要分段重新标定。`sources` 报告每源最近到达的样本，`used_sources` 报告所消费的具体样本和支持区间。年龄与延迟统计按评价决策加权，分母随指标保存。连续失效时长为该段中连续失败决策的首末时间差，单点失效记录为 0 ns 并保留失效计数。分辨率、独立性和覆盖证据不足时，误报保持 `UNAVAILABLE`。没有出现检测只报告回放窗内未见，瞬时抖动以相邻可测决策的边沿次数描述。

## 最小实采材料

| 需要提供 | 可以解锁的验收 |
| --- | --- |
| 同一次采集的机体与甲板 pose/twist，原始 sample、记录器 arrival、估计及监督决策 tick、任务起点、reset/重启 ID。每个时钟附共同触发、校时日志或有界偏移与漂移依据。 | 共同物理时刻、延迟和有效率可核验。没有到达或校时依据就无法作因果验收。 |
| 对应实物的 IMU/相机内外参、重力和 IMU 偏置、姿态四元数约定、pose/twist 参考点、甲板标记至顶面中心及目标点、机体至足点。若存在 IMU 杆臂，附同历元角加速度或能由过去样本获得的标定算法与误差。 | 几何变换、foot/target 速度和 IMU 残差可核验。 |
| 同时段的实际执行记录、模型换算及其适用区间、版本和误差，以及实物质量。记录模型需要的电机转速、执行量、供电或其他输入，附原始日志路径、SHA-256 和区间 ID。 | 执行力和残差代理可核验，模型误差和实物标定决定承载代理的解释范围。 |
| 探针/触地开关等独立首触记录，以及独立垂向载荷或已定义、已标定的支持状态时间序列，记录分辨率、误差、触发定义及无接触时间段。独立相对位姿/速度/姿态参考用于误差评分。 | 首触和充足承载分别评分。完整正负覆盖支持漏检、误报与抖动判读。独立运动学参考与实物误差要求支持运动学通过判定。 |
| 若需完整 39D，附任务开始的内存快照、各 actor 决策时的实际内部参考速度、加速度、限速后 stage、Supervisor 状态和观测版本。 | 逐字段重建记录的决策输入，并区分实际历史和本回放的 Supervisor。 |
| 至少提供能独立划分的完整校准与评价记录，附原始材料的来源、设备、采样率、路径及散列。另附项目采用的实物误差和持续承载要求及其依据。 | 区分探索性结果和正式评价，并判定实物验收。 |

2026-11-19 的移动船舶场景采集同时登记下列元数据。按采集 ID 和记录器时间关联到现有采集段，沿用既有回放接口。

| 需要登记 | 用途 |
| --- | --- |
| 船舶标识或可追溯匿名 ID、船型、尺度、吃水和装载状态，注明对应采集段。 | 关联船舶响应、工况与采集范围。 |
| 同窗口海况及来源，注明 Hs、Tp、波向、传播方向或来向、基准轴、测点、时间窗和不确定度，有谱或方向谱时保留原文件及摘要。 | 对照输入海况，核验波向和频率约定。 |
| 同窗口船艏向和航迹、对地及对水航速（按实测可用性分别登记），注明坐标基准、时标、采样率和操纵状态。 | 核查相对波向、运动速度与遭遇条件。 |
| 船体参考点、甲板顶面中心、标记、着陆目标及有效区域，提供轴向、姿态约定、固定杆臂、测量来源和误差。 | 从同点 pose/twist 重建目标与足点的相对运动，判定区域覆盖。 |
| 若有船舶模型、RAO 或外部轨迹，登记来源、版本、许可、船舶/工况覆盖、幅相、频率和参考点约定，并附原始记录路径与 SHA-256。 | 核查场景证据适用范围和能否复算。 |

这批数据可先用原格式交付，连同时间与标定证据。将来如需导入器，只针对实际记录的原生格式补齐。

## 本轮运行证据

| 项目 | 状态 |
| --- | --- |
| SOFTWARE | PASS |
| REAL_REPLAY | BLOCKED_DATA |
| KINEMATIC_VALIDATION | NOT_EVALUATED |
| SUPPORT_VALIDATION | NOT_EVALUATED |
| OBSERVATION_EVIDENCE | KINEMATICS_ONLY |
| PX4_CLOSED_LOOP | NOT_RUN |
| FINAL_METHOD | NOT_COMPLETE |

主仓库和冻结工作树中没有找到符合要求的实采文件或配套实物标定。清点记录了 271 个仿真 trace 类工件和 336 个历史仿真账本类工件的路径及散列。旧 NPZ 均为项目仿真 rollout。u020 文件 SHA-256 与冻结值一致，input RMS 散列沿用冻结登记。本轮策略推理、训练、仿真回合、`env.step` 和实机运行均为 0。 [清点清单](../../benchmarks/landing_v2/real_state_replay_v1/inventory.json) · [历史路径与 SHA-256](../../benchmarks/landing_v2/real_state_replay_v1/inventory.jsonl.gz)

### CPU 复算

在本轮工作树根目录执行。需要 PyTorch 和 Matplotlib。本机使用冻结实验记录中的解释器，关闭可见 GPU。

```bash
replay_python=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
replay_output=$(mktemp -d)
env CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 "$replay_python" \
  scripts/landing/offline_state_replay_v1.py \
  tests/landing_v2/fixtures/offline_replay_v1/manifest.json \
  --output-dir "$replay_output/synthetic"
```

合成输入有 24 个决策，其中 1 个校准决策独立列示。评价段 23/23 个位姿有效，载荷 19/23 个有效，对齐失败 0/23。190–220 ms 的 4 个决策缺少对齐 IMU，失效首末跨度 30 ms。机体和甲板的年龄中位数、P95、最大值均为 0 ms。IMU 和执行器分别为 0、29、40 ms。每项的年龄和延迟分母均为 23。所有已记录来源的延迟统计均为 0 ms，这是样例的时间构造。参考和估计在 50 ms 有一条同历元解析对照，位置、速度和姿态误差均为 0。初始化与控制历史未录入，完整 39D 行为 0/23。 [机器可读汇总](../../benchmarks/landing_v2/real_state_replay_v1/synthetic/summary.json) · [逐样本诊断](../../benchmarks/landing_v2/real_state_replay_v1/synthetic/diagnostics.jsonl) · [39 个分量来源表](../../benchmarks/landing_v2/real_state_replay_v1/synthetic/field_sources.json)

| 独立合成参考或估计事件 | 区间或时刻 | 估计与对应参考的时差 |
| --- | --- | --- |
| 参考首触 | 28–30 ms | |
| 估计首触 | 30 ms | 0 至 +2 ms |
| 参考持续承载 | 48–50 ms | |
| 估计 qualified_support | 30 ms | −20 至 −18 ms |
| Supervisor 建议接管 | 150 ms | +100 至 +102 ms |

本例在首触时向冻结估计器提供 0.5 m/s² 法向残差，合成质量 0.2 kg 产生约 0.1 N 代理，因此冻结支持判据早于独立定义的承载事件触发。之后经过 120 ms 合格驻留才产生 Supervisor 建议。0.006 N 扣减和冻结几何/力门槛只保留仿真假设含义。未标定的可计算残差可以保留数值，载荷有效性、承载资格和完整 39D 证据保持缺失。 [时序与年龄图](../../benchmarks/landing_v2/real_state_replay_v1/synthetic/timeline.png)

### 验证和限制

21 项回放测试覆盖参考点、旋转、到达门限、时钟、重复/乱序/重置、载荷失效、39D 之外的诊断、独立参考、缺历史和 CPU CLI。另通过 5 项几何、5 项状态源和 22 项载荷回归测试。两次 CPU CLI 生成的 5 个文件逐字节一致。独立审查复现并修复了未知质量、冲突执行区间、独立参考对齐、回溯超时、非有限派生加速度、无标定载荷进入 39D 及空校准段误分级的问题。 [测试分组、命令及工件 SHA-256](../../benchmarks/landing_v2/real_state_replay_v1/verification.json) · [源码、配置及输入 SHA-256](../../benchmarks/landing_v2/real_state_replay_v1/synthetic/fingerprints.json)

当前只支持已归一化 JSONL、按固定有界时钟偏移的同名义历元配对，以及单个实际力区间覆盖 IMU。独立相对状态参考需满足与记录器时钟的单独对齐检查。缺少可用且独立的实际校准与评价段时，实采汇总标为探索性。暂以事件区间评分，连续负标签的误报率为 `UNAVAILABLE`。本轮定向测试与合成样例提供软件证据，实物精度与承载状态以表中状态为准。
