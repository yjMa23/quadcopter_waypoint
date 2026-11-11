# 面向移动旋转甲板的分层 RL：主线重构设计

日期：2026-11-10。设计基线：`feat/cpu-reference-landing-loop` / `ab8505b`，以执行时 Git 检查为准。

## 1. 唯一方法目标

RL 学习**三维甲板相对速度 + 连续着陆阶段**，解析模块负责接触点刚体运动补偿、可执行参考与终端协调，复用真实 PX4 的明确控制层，最终形成视觉/估计输入下的移动旋转甲板自主降落方法。

不是 feasible-opportunity selector，不是只做静止甲板 BC，不是把 CPU 仿真和测试数量当作最终成果。旧 `RL_PROJECT_FINAL_RESEARCH_TARGET.md` 中“RL 不再作为核心、只条件式选择候选”的优先级已与本次用户确认方向冲突；执行者应保留旧文档副本并更新当前目标，不擅自改写 MPC 仓库。

本次实施交付到：**新主环境 + 统一数学/信息/执行合同 + 代表性移动旋转场景 + 有预算的学习实验 + 尽早的 PX4 SITL 接口验证**。视觉实测标定、HIL、真实硬件飞行属于后续里程碑，不在本轮自动操作硬件。

## 2. 方案选择与边界

已讨论的三种方式：
1. 继续在七层旧 Env 继承链加子类：改动少，但隐式 reset/reward/control 副作用继续累积，不采用。
2. 换引擎、重写算法、全部清空：将重复已解决的运动和 reset 问题，不采用。
3. **直接继承 DirectRLEnv，组合复用可靠部件，重建主执行链**：采用此方案。只对需要替换的后端定义接口，不建立通用机器人平台。

保留：物理频率甲板驱动、native reset、数学工具、已验证的低层响应近似、标准 PPO、checkpoint/RMS/实验追溯经验。
重做：主 Env 的编排、控制可用状态与评价真值分离、参考点合同、终端可行性、奖励和期限语义。
归档：历史 Direct/Fixed/ContinuousStage/ReferenceLoop-v1 与旧诊断的入口和结构绑定测试。先保证可回退，再移出新主线依赖；不删除唯一实验原件，不改写已发表/已保存结果。

旧阶段的“禁止改奖励/控制器”仅对对应冻结实验有效，不是新版本的永久限制。新版本可改变方法，但一次实验只改变清楚的因素并保存新版本；不可事后放宽成功定义。

## 3. 当前已核实的出发点

- 当前 v1 已有 CPU 完整 reset、物理时间评价、公开规则 baseline、5+2 次 PPO 更新往返；它不是已训练成功的分层策略。
- 当前 v1 正式路径关闭 deck-normal 姿态混合；近接触 -0.30 m/s 为仿真参考，不等于实测撞击速度或实机建议。
- v1 的控制接管使用真实接触谓词；不能称为已有可部署接触估计。
- v1 42D、CPU-only、wrench unload、10 s timeout 等是历史版本决策，不是新主线必须沿用的约束。
- 现有 PhysX CPU/readback 路径可作参考；新版 GPU 未资格化。CPU learner 和 CPU physics 是不同选择。
- 2026-11-10 只读发现 `/opt/ros/humble/setup.bash`、`/usr/bin/docker` 存在；当前 shell 未载入 ros2/gz/MicroXRCEAgent，限定深度目录查找未找到 PX4-Autopilot。不能据此宣称整台机器未安装 PX4。执行阶段应继续有界发现，不猜连接地址。
- 实际无人机型号、质量、惯量、起落架、电机/推力曲线未在本轮材料中确认。Crazyflie 为历史仿真模型，禁止写成用户实机型号。

## 4. 架构与数学合同

### 4.1 主数据流

`SensorPacket -> StateEstimate -> ObservationEncoder -> RL action -> RelativeReference -> TerminalCoordinator -> ControlBackend -> Physics`

独立旁路：`TruthSnapshot -> LandingEvaluator -> reward / termination / evidence`。

策略、参考适配器、接管逻辑不得获得 TruthSnapshot/contact force/安全评价真值的对象引用。ideal-state 模式只能作为显式标签的研究基线；最终控制接管默认使用 emulated-estimator 可用信号。实际视觉/飞控状态随后实现同一 SensorPacket 合同。

### 4.2 坐标与点定义

世界 W 为 ENU，机体 B 为 FLU，甲板 D 原点/轴在 schema 中固定；内部四元数 wxyz。只有 PhysX xyzw 和 PX4 NED/FRD 边界进行显式转换。

`c` 为固定在甲板上的目标触地点，`f` 为固定在无人机上的接触参考点，`b` 为飞控速度所对应的机体参考点。接触点几何偏置写入 VehicleModel；不把 bounding box proxy 当实际穿透。

本设计将动作前三维定义为：`u_D = R_D^T (v_f - v_c)`，单位 m/s；它不是直接的旋转坐标位置导数，也不是未经声明的 COM 速度。

- `p_c = p_D + R_D r_Dc`
- `v_c = v_D + omega_D × (R_D r_Dc)`
- `p_f = p_b + R_B r_Bf`
- `v_f = v_b + omega_B × (R_B r_Bf)`
- `e_D = R_D^T (p_f - p_c)`
- `d(e_D)/dt = u_D - omega_D^D × e_D`
- `v_b_ref = v_c + R_D u_D - omega_B × (R_B r_Bf)`

执行端使用估计量，并限制完整 world reference（包括补偿项）的速度、加速度和变化率；同时记录 raw/applied reference 和饱和。不能只限制 RL 分量而放任甲板前馈超过飞控能力。若修改点定义，必须整体重推 schema，不能只添加一个角速度减项。

第四维映射为 `s∈[0,1]` 的连续着陆承诺，保留滤波和变化率限制。飞行阶段允许降低 s 以减小承诺；安全监督只负责越界/异常 veto、可恢复条件与控制权交接，不用硬规则替 RL 决定全部阶段。接触确认之后的机械卸载是确定性职责，不包装成 RL 学到的动作。

### 4.3 观测合同

不预先指定 22/42/其他任意维数。先用字段表与切片生成 encoder，再冻结 `obs_schema_v2.json` 和维数/hash。至少包括：估计接触点位置/速度误差、相对姿态/法向和相对角速度、可用机体状态、上一应用参考/阶段、监督器估计状态、实际数据年龄/有效位、任务剩余时间。

sensor_emulated 模式只能由可测通道生成估计；记录延迟、噪声和滤波参数；不可从未来轨迹或 ContactSensor 真值生成控制用接触位。接触估计可使用几何接近、相对速度及 IMU/已知推力的外力残差，阈值在开发校准数据上确定，保存假阳性/漏检/延迟；不声称硬安全保证。

actor 输入只用可部署类别的信号。第一版 actor/critic 共用输入，暂不引入特权 critic/RNN/Transformer。估计时间历史需要缓存时，用最小因果滤波；不以混合坐标本身为 bug，但字段必须唯一明确。

### 4.4 控制路线

优先 Route A：`velocity + acceleration feedforward + yaw/yaw_rate` 的 PX4 速度级接口。TerminalCoordinator 在可行的加速度/推力方向集合内改善姿态接近，并保留速度误差约束；不能把任意 q_deck 与独立速度要求一起发送。

纯函数 feasibility checker 要能拒绝不相容的请求。投影可用低维解析投影或小型确定性优化，不上大规模 NMPC，不引入 RL 电机控制。计算推力方向时必须使用最终可执行的加速度，不允许旧式独立 SLERP 姿态搭配未改变推力范数。

Route B 仅在 Route A 对预先声明包络明显不足且有 source/SITL/可行性证据后，作为独立配置实现终端姿态+推力接管；此时要明确 bypass 速度环、平滑交接、归一化推力标定。RL 输出仍是速度与 s。没有该证据时不开发两套完整架构。

PX4-like 仅作为 surrogate；保留纯数学和结构，完成速度阶跃、变化率/倾角限制、饱和、终端交接响应对照。真实机型未确认时报告 SIM_MODEL_ONLY，不假设 Crazyflie 与未来 PX4 实机相同。

### 4.5 生命周期和评价

控制 Supervisor 使用 StateEstimate；Evaluator 使用真实物理子步。Evaluator 只能评价/奖励/终止，不能替控制器决定何时卸载。可重用旧 lifecycle 的计时和样本消费机制，但不得继续让同一个 truth safe_contact 同时控制 actor/卸载并裁判成功。

第一版评价保持已有接触和安全阈值；连续支持0.12s、卸载0.40s、零输出后保持1.00s作为已存在的仿真参考协议。所有值集中配置。移植时先保留，然后再在独立版本中依据实机修改。

成功要求：真实安全支持、执行的卸载完成、零输出后真实安全保持；fatal优先，支持事件不覆盖随后失败，未reset的环境不可被其他行reset推进。控制估计假阳性导致的卸载必须被真值评价暴露，不可强制重新定义成功。

接管前失接触允许在可恢复空间内恢复飞行；卸载开始后的异常先记录明确失败并输出有限的仿真安全处置，不在本轮实现无人监督的实机复飞。恢复状态不能无限循环；次数和时间计入成本。

任务期限第一版仍是10.0s，并明确改为**任务内在期限**：剩余时间进入观测；完整成功/失败/期限到达均 terminated，外部采样中断才 truncated。期限改变属于新 task config，不能用延长时长掩盖旧失败。终止时 V bootstrap=0；外部截断使用终止前next-observation，禁止bootstrap到reset后的状态。

### 4.6 奖励和控制权

RewardModel 独立，不继承旧 Env._get_rewards。复用现有80成功/-30失败作为初值；其余旧系数只作为有记录的起点，不自动继承未使用的项。

首版奖励必须由实际状态和参考执行组成：位置进展、接触点精度、近接触速度/角速度/姿态、时间/恢复/饱和、成功失败。几何近接触权重由观测距离/真实评价几何决定，不能由策略声明s决定是否处罚；不再复用terminal_alpha作为奖励开关。同物理轨迹下仅改变s不得凭空获得“任务进展”。

Task T7 在训练前将完整公式、所有数值/归一化尺度冻结到reward_v2.yaml。允许工程师基于已有尺度定一个最小版本，但必须先运行成功/等待/明确失败/控制接管四组回报检查，出现明显排序矛盾才单独修正；不能一边训一边悄悄改权重。

控制权被Supervisor接管后，动作不能继续通过stage相关项影响回报。PPO第一版保留标准算法，让此段动作在物理和奖励上均无影响；BC对接管段不计算动作模仿损失。需要优化样本效率时再单独验证actor-loss mask，不私自改PPO。

## 5. 第一轮场景、预算和证据

以下是工程验证范围，不是用户实机包络，也不是海况等级认证。

- `legacy_easy_replay`：旧static/translation/heave分布，只有移植对照用途。
- `approach_static`：相对水平初始偏差≤0.30m、clearance0.40–1.00m，非仅±0.02m/0.25m。
- `moving_warm`：水平速度每轴≤0.15m/s，heave幅值≤0.06m、频率0.08–0.20Hz。
- `rotating_warm`：roll/pitch各≤3°，频率0.08–0.15Hz；yaw幅值≤10°、频率0.04–0.08Hz；目标横向偏心每轴≤0.05m。
- `combined_warm`：以上温和范围组合；初始化几何必须满足地面/甲板安全约束。
- `legacy_mixed_stress`：原mixed范围保持为回放和压力检查，不作为新结果的方便筛选器。

yaw运动可存在而不要求所有实验都船艏对齐；heading-alignment是显式模式。任何随机场景生成实际轨迹都要检验速度/加速度/角速度界，不只限制姿态幅值。

dev历史seed145/146/147只用于回归。新训练场景集合1000–1127，验证2000–2031；3000–3063保留为后续独立测试，不在本轮调参中使用。训练随机种子42/43与场景seed分开记录。

第一轮不承诺最终成功率：规则基线需在原easy对照上无新增物理错误、在温和移动/旋转场景证明可执行；复杂场景允许真实失败，但不允许假阳性成功。首次学习试验至少覆盖旋转或组合运动，不能只做静止BC。

预算：BC最多256个完整教师采集尝试、最多30 epochs；PPO scratch与BC-init各2个训练seed，每个最多500 updates，N=16/H=24 => 每run最多192000 transitions，最多768000 PPO transitions。每100updates验证；确认数据不足或实施bug可在预算内修复后复跑，任何消耗仍记入预算。1次预登记的reward/controller修订为上限，超过须交付具体实验结论，不无限续训。

PPO性能不足是实验结果，不要求工程师调整判据直到成功。正式多seed优势、完整消融、实机鲁棒性在此pilot后做。

## 6. GPU和部署不再混淆

CPU reference正确性、GPU物理资格化、GPU learner加速、渲染GPU为四个独立状态。新代码不硬编码learner必须CPU；以固定输入/保存加载验证CPU物理+CUDA learner，但不宣称提高吞吐。

本轮GPU物理只复用已有候选证据/做一次同配置能力检查，不能大规模追逐新接口；全部训练可使用CPU参考。后续性能任务才增加并行度，不把GPU失败变成主线全停。

PX4需在大规模训练前做接口小试验。能够发现并使用已有SITL则执行；没有运行环境时交付纯消息合同、回放验证与准确依赖清单，并继续CPU模拟工作，但将deployment gate标为NOT_RUN而非PASS。不得把消息构造测试叫SITL。

实机飞行、解锁、真实电机输出不在此授权内。SITL只连接显式localhost仿真端点，校验模拟器身份，不能自动连接串口或发现网络中真实飞控。

## 7. 成果和完成定义

分别报告architecture、physics/reset、state-source、reference/control、baseline、learned-policy、PX4-SITL、GPU、legacy-artifacts九项。学习失败/外部缺件不会抹去已完成重构，但不能统称最终方法完成。

完成第一轮重构需：旧基线可追溯；新任务无旧Env继承/内部状态依赖；统一数学与观测；独立控制估计/评价；标准训练往返；移动/旋转基线；有界学习结果；真实PX4验证状态和下一缺口明确。

最终方法完成仍需：移动旋转场景的学得策略、与固定阶段/规则/传统方法的公平对照、连续阶段/补偿/协调消融、多训练seed统计、估计/延迟/动力学差异验证、PX4闭环及受控实机证据。

## 8. 外部合同依据（执行时按本机实际固件版本再次核对）

- PX4 v1.16 Offboard： https://docs.px4.io/v1.16/en/flight_modes/offboard
- PX4控制结构： https://docs.px4.io/v1.16/en/flight_stack/controller_diagrams
- Gymnasium期限语义： https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/
- 本机已验证的native reset及v1结果：`docs/native_reset_resolution.md`、`docs/cpu_reference_loop_acceptance.md`。
