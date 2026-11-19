# Goal：真实相对状态估计与接触承载识别的因果离线回放验收

任务标识：real_state_replay_v1

## 1. 最终研究目标与本轮目标

项目最终目标保持不变：

面向移动旋转甲板，采用三维接触点相对速度与连续 stage 的分层强化学习参考规划，
通过 Reference Adapter 和可复用的 PX4 底层控制完成自主着陆。

本轮只推进其中一个具体缺口：

建立可运行的真实传感数据离线回放链，核对坐标、参考点、时间、观测有效性，
以及首触至持续承载的识别时序，为现有 39 维因果观测接口提供可追溯证据。

本轮交付必须包括实际可执行的软件、验证结果和证据报告。
不要只给分析或下一份计划。

如果真实数据缺失，仍完成可以独立完成的软件和合成验证，
明确标记真实验收 BLOCKED_DATA，并交付最小采集清单后停止。

## 2. 冻结起点与已有结论

实验工作树：
/home/wlsea1/quadcopter_waypoint-stage-confirmation

允许访问的主仓库：
/home/wlsea1/quadcopter_waypoint

本轮必须基于冻结提交：
7b633dc65ec20d74c32d81bb2656f9869fe482f1

冻结策略：
support_load_ppo_v1/fixed/u020.pth

SHA-256：
1dc03e8b91227b6ab3c5fe60fbe347363e39e8be18b053c881f815bcd8d34b56

已冻结结论：
- 正式实验 192/192 槽位有效，189 成功、3 失败。
- h090 的减载没有得到独立确认。
- tilt5 的早期接触减载部分复现，但 u020 为 29/32 成功，
  fixed-stage 和 rules 均为 32/32。
- 工程价值仍为 UNRESOLVED。
- 当前资格仍为 SIM_MODEL_ONLY。
- 真实状态估计与真实 PX4 闭环分别待验收。

这些历史结论、数据、判据和失败记录不得改写。

开始时核对：
- git status
- 当前 HEAD、分支和 worktree
- 冻结提交是否存在
- 本任务可访问的路径
- 相关 AGENTS.md 指令

使用工具支持的合法隔离方式，从上述冻结提交建立本轮工作区。
建议分支：feat/landing-v2-real-state-replay-v1

注意主仓库当前 checkout 可能仍停留在旧版本，不能直接以其 HEAD 开发。

若 DevSpace 不允许直接访问原隔离目录，
可以从允许主仓库的 Git 对象核验冻结版本，并使用其支持的隔离工作区。
不得绕过路径限制。

保留用户已有改动，不 reset、不清理、不覆盖旧输出。
本轮只做本地提交，不合并、不推送。

## 3. 先读真实实现，沿用现有组件

优先读取：

docs/landing_v2/stage_confirmation_v1.md
docs/landing_v2/px4_contract.md
configs/landing_v2/obs_schema_v2.json
configs/landing_v2/evaluator.yaml

以下路径均以
source/quadcopter_waypoint/quadcopter_waypoint/
为前缀：

landing_v2/contracts.py
landing_v2/geometry.py
landing_v2/observation.py
landing_v2/supervisor.py
landing_v2/reference.py
landing_v2/checkpoint.py
tasks/direct/ship_landing_v2/env.py

相关测试：

tests/landing_v2/test_state_sources.py
tests/landing_v2/test_geometry.py
tests/landing_v2/test_support_load.py

复用现有链路：

SensorPacket
→ ObservationProvider
→ StateEstimate
→ ObservationEncoder
→ 39D observation

Supervisor 作为独立的估计接管时序诊断。

不要重新实现一套平行的接触估计器、监督状态机或39维编码器。
回放入口必须能在纯 CPU 下运行，不依赖启动 Isaac/Kit/PhysX。

## 4. 本轮范围

允许：
- 数据和标定材料的有限清点。
- 严格的数据读取、坐标转换、时间对齐和回放适配。
- 必要的纯 CPU 测试、报告和可视化。
- 在输入证据充分时，执行冻结策略的离线影子推理。
- 保存现有估计器的失败、缺测和不满足合同的结果。

本轮新增预算：
- PPO：0
- BC：0
- teacher：0
- 新仿真回合及 env.step：0
- 实机控制与飞行：0

冻结以下内容：
- u020 权重及 input RMS。
- 39D schema、字段顺序和含义。
- 四维动作接口。
- reward、Reference Adapter 和 Supervisor 的控制判据。
- 原仿真成功标准及 10 s 期限。

真实数据使用的质量、外参、参考点偏置等参数，
必须来自对应实物的资料或标定，单独记录；
不能覆盖原仿真参数或冒充历史实验的配置。

## 5. 阶段 A：有限数据清点与回放合同

只搜索本项目，以及项目文档明确引用且当前允许访问的数据目录。
不扫描整个主机，不进行无边界数据搜寻。

清点可能的：
- rosbag / rosbag2 / MCAP / ULog；
- 原始或已导出的传感器时间序列；
- 相机内外参、IMU外参、机体与甲板参考点标定；
- 质量、执行器或推力模型资料；
- 独立的触地与承载参考记录。

每份候选数据记录：
- 路径、SHA-256、来源和采集设备；
- 真实 / 仿真 / 合成；
- 时间范围、采样率、字段、单位和坐标系；
- 时钟域、采样时间、到达时间是否可得；
- 是否具有对应标定和独立参考；
- 能支持哪些验收项、缺少哪些条件。

旧仿真回合 CSV、已有 actor replay、PhysX trace
不能归类为真实传感器记录。

基础输入只实现一种严格的规范化 JSONL 格式。
只有确实找到真实原生记录，且环境已有读取能力时，
才增加实际需要的一种原生格式适配。

不得为了本轮同时建设 ROS、ULog、MCAP 多套通用数据框架。

在正式分析前保存并冻结：
- 输入 manifest；
- 字段映射；
- 时钟和因果对齐规则；
- 校准段与评价段；
- 指标、缺失处理和结果状态定义。

按完整采集序列或独立试验划分校准与评价，
不得随机拆分相邻帧来制造独立验证。
只有一个无法独立划分的记录时，如实标为探索性结果。

## 6. 阶段 B：坐标、时间与载荷输入适配

### 6.1 坐标与参考点

内部沿用：
- W：ENU；
- B：FLU；
- 四元数：wxyz；
- SI 单位；
- D 原点：甲板顶面中心；
- body pose 与 velocity 必须属于同一参考点。

对输入明确：
- ENU/NED、FLU/FRD、相机坐标的转换；
- 四元数排列、旋转方向；
- 相机/IMU到机体的外参；
- 甲板标记到顶面中心和目标点的外参；
- 机体到 foot proxy 的偏置。

复用 geometry.py 计算两侧 omega×r：

p_f = p_b + R_WB r_bf
p_c = p_D + R_WD r_dc
v_f = v_b + omega_b_W × (R_WB r_bf)
v_c = v_D + omega_D_W × (R_WD r_dc)

e_D = R_DW (p_f - p_c)
u_D = R_DW (v_f - v_c)

不得把旋转坐标系中的 e_D 导数直接当作 u_D。

仿真 Crazyflie 的质量、foot 偏置和甲板几何
不能作为未知实机的默认标定。

### 6.2 时间与因果性

每个源分别保留：
- 原始 sample time；
- arrival / available time；
- clock domain；
- 时钟转换依据及不确定性；
- 派生量的参考时刻和来源样本。

在任一决策时刻 t：
只允许使用 available_time <= t 的数据。

插值、滤波、差分、坐标变换和预测均受此规则约束。
禁止使用未来帧补齐、居中差分或整段平滑后，
把结果当作当时可用的在线估计。

机体与甲板状态必须有明确的共同物理参考时刻，
不能直接相减不同时间的状态。

现有 SensorPacket 只有一组 sample/arrival 时间：
必须说明如何保守表达多源数据时效。
不得用最新源时间或融合输出时间刷新旧数据的年龄。

分别报告：
- 每源年龄；
- pose 可用率；
- load 可用率；
- 对齐失败率；
- 连续缺测时长。

保留现有 120 ms 位姿有效期和 30 ms 载荷有效期。
新增的对齐质量检查单独记录，不悄悄修改冻结控制逻辑。
无法满足既有接口语义的片段应降级或拒绝，并说明原因。

Supervisor 按实际经过时间推进。
不能把“每到一个包”当作固定10 ms，也不能让重复包累计承载时间。

缺少到达时间、时钟映射或同步证据时，
不能假定零延迟或已同步。

### 6.3 IMU与载荷代理

明确真实 IMU 记录的是比力还是线加速度，
处理坐标、重力、偏置以及必要的参考点杆臂影响。

冻结实现中的 predicted_acc_w 来自当时实际施加的力：
不是 actor 输出，不是加速度前馈，也不是速度设定值的简单差分。

真实回放使用当时实际执行命令及可核验的执行器/推力模型，
与 IMU 的采样时刻和支持区间对齐。

若只有设定值、缺少推力模型证据：
- 可以完成运动学回放；
- 载荷代理可信度和承载验收标为不可核验；
- 不得填0或用影子策略的新命令替代。

明确区分：
1. 残差是否可计算；
2. 载荷代理是否有标定依据；
3. 是否已经验证真实承载。

现有 0.006 N 扣减只作为冻结仿真假设展示。
不得称为实机误差界或置信下界。

## 7. 阶段 C：39D接线与接触承载时序

逐字段生成39D来源表，特别说明：
- previous_v_w / previous_a_w 是参考历史，不是实测速度/加速度；
- stage 是经原逻辑处理后的内部状态；
- supervisor 是估计状态机历史；
- remaining_s 来自预先已知期限和任务起点。

禁止用录制文件终点、最终着陆时刻或最终失败时刻生成 remaining_s。

输出按证据分级：

A. KINEMATICS_ONLY
只有可核验的运动学及部分传感字段。
缺失项明确保留，不能补零冒充完整实录观测。

B. FULL39D_RECORDED
有充分的原始记录、控制历史、初始化和任务时钟，
能够逐字段重建原输入。

C. FULL39D_SHADOW
部分控制记忆由受控影子执行生成。
逐项标记影子来源，不声称等价于实际已执行的历史观测。

缺少历史时，不强行执行冻结策略推理。
若进行影子推理：
- 复用严格 checkpoint 加载；
- 不跳过 hash/schema/RMS 检查；
- 不更新网络或归一化；
- 输出只作诊断；
- 不反馈为这条实测轨迹的实际执行输入。

除39维以外，单独保存诊断字段：
contact_estimate、load_proxy_n、load_lower_n、
load_valid、qualified_support、supervisor状态、
承载计时、接管建议时刻和全部失效原因。

独立参考仅进入评分支路：
- 触地开关只能证明相应接触事件；
- 接触不自动等价于足够承载；
- 不用估计器自身输出或supervisor状态作为其正确性标签；
- 独立载荷、支持状态或其他参考应注明定义、误差和分辨率。

没有独立参考的指标标 UNRESOLVED / UNAVAILABLE，
不得把“没有标签”报告成“零误报”。

## 8. 阶段 D：必要验证与真实数据分析

软件及合成测试至少覆盖：

1. 坐标和参考点转换：
   用解析案例核对旋转、omega×r、u_D与e_dot_D区别。

2. 无未来泄漏：
   修改时刻t之后才到达的数据、标签或文件结束信息，
   t及此前的估计和观测输出必须不变。

3. 异步载荷输入：
   IMU新鲜但执行器证据过期时，
   不能凭IMU或融合输出时间判定载荷有效。

4. 乱序、重复、丢包、NaN、长时间戳和reset：
   不制造有效状态，不继承上一段承载计时。

5. 物理时间：
   回放倍速和重复包不改变120 ms持续承载判断。

6. 历史及标签隔离：
   缺控制历史不能冒充FULL39D_RECORDED；
   更改独立评分标签不能改变估计链输出。

7. 端到端合成样例：
   读取、回放、输出与汇总可重复；
   样例明确标为SYNTHETIC。

合成测试不启动物理仿真，不计为真实精度验证。

如有合格真实数据，冻结合同后进行正式回放，报告：
- 每项指标有效分母及缺失原因；
- 每源年龄/延迟的中位数、P95、最大值；
- 位姿与载荷可用率、最长连续失效；
- 有独立参考时的相对位置、速度、姿态误差；
- 首触识别、承载识别及接管建议时差；
- 漏检、提前识别、抖动和不确定事件。

接管时序应分别展示：
参考首触 → 估计首触 → 参考持续承载 → 估计qualified_support
→ supervisor接管建议。

参考事件不具备足够时间分辨率时，报告其不确定区间，
不得给出虚假的毫秒级精度。

工程阈值有来源才判定通过。
没有实机标定、误差要求或独立参考的项目保留未决状态，
不能为让报告通过自行设定有利门槛。

允许只读引用既有60039、60049、60063失败记录解释关注点。
本轮不宣称已经解释或修复这三个闭环失败。

## 9. 最小交付结构

优先采用以下新增路径；如已有同职责实现则复用：

source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/offline_replay.py
scripts/landing/offline_state_replay_v1.py
tests/landing_v2/test_offline_state_replay.py
tests/landing_v2/fixtures/offline_replay_v1/
docs/landing_v2/real_state_replay_v1.md
benchmarks/landing_v2/real_state_replay_v1/

文档先保存本Goal与输入合同，执行后补充结果。
正式输入清单和参数在分析前冻结。

交付至少包含：
- 一条经过实际运行验证的CPU回放命令；
- 合成样例及预期结果；
- 数据manifest和逐字段来源表；
- 配置、输入与源码指纹；
- 分组测试结果；
- 逐样本诊断和机器可读汇总；
- 少量用于解释时序/缺失的图；
- 真实数据缺口与最小采集清单。

若无真实数据，采集清单明确写出：
需要记录的字段/话题、时间戳、标定、实际执行信息、
独立触地/承载参考，以及缺少每一项会阻塞什么结论。

不要求购买设备，不自行执行实机采集或控制。

## 10. 完成状态和停止条件

必须分别报告：

SOFTWARE：
PASS / FAIL

REAL_REPLAY：
ANALYZED / BLOCKED_DATA / BLOCKED_CONTRACT / NOT_RUN

KINEMATIC_VALIDATION：
PASS / FAIL / UNRESOLVED / NOT_EVALUATED

SUPPORT_VALIDATION：
PASS / FAIL / UNRESOLVED / NOT_EVALUATED

OBSERVATION_EVIDENCE：
KINEMATICS_ONLY / FULL39D_RECORDED / FULL39D_SHADOW

PX4_CLOSED_LOOP：
NOT_RUN

FINAL_METHOD：
NOT_COMPLETE

允许：
SOFTWARE=PASS，同时 REAL_REPLAY=BLOCKED_DATA。

这表示软件交付完成，真实验收尚未完成；
不能合并写成“真实状态估计验收通过”。

真实数据不足时：
完成软件、合成验证、阻塞说明和采集清单后停止。

真实数据充分但结果不通过时：
保留失败并给出首要缺口，完成本轮报告后停止。
不要自动修改估计阈值、Supervisor、策略或扩大实验。

只运行新增功能及直接相关的定向测试。
必要修复后验证受影响部分即可，不重跑全历史矩阵。
最多进行一次独立收尾审查，不扩展为新一轮算法研发。

最终回复：
1. 软件交付状态与真实验收状态；
2. 实际使用了什么真实数据；
3. 39D证据等级；
4. 坐标、时间、承载链上最重要的发现；
5. 实际命令与交付路径；
6. 本地提交和工作区状态；
7. 若阻塞，下一次只需补齐的具体材料。

不得由离线或影子回放宣称：
真实闭环成功率、真实减载收益、PX4安全接管，
或连续stage的独立创新价值已经得到证明。