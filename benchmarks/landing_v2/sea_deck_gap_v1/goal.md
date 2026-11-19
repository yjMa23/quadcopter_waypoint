# Goal：面向真实海况移动船舶甲板的任务对齐、随机运动接入与冻结策略差距评估

你正在 毕设_RL 项目中工作。直接执行本 Goal，完成实现、必要验证、预算内实验和结果报告。遇到明确的外部阻塞时，完成仍可执行的部分，保留阻塞证据，不通过扩大范围或放宽验收条件继续。

## 一、最终目标与本轮完成条件

项目最终目标修正为：

在明确的船舶、海况、航行状态和飞行器作业域内，实现面向真实海况下移动船舶甲板的自主降落。最终证据链需要覆盖相对状态估计、接近与首触、持续承载、终端接管，以及真实控制链中的执行表现。

当前的“三维甲板相对接触点速度 + 连续 stage + 刚体补偿 + Reference Adapter + PX4 速度级低层”是候选技术路线。是否保留连续 stage，应由后续证据决定，不能把证明 stage 有效当成最终目标。

本轮完成条件：

1. 当前目标文档与上述最终目标一致。
2. 查清现有 v2 运动模型和历史 Sea-State 模块的实际调用关系。
3. 在不改变控制与成功判据的前提下，将已有随机海况代理模型接入 v2。
4. 冻结场景、模型假设、代码、检查点、种子和预算。
5. 对冻结 u020 与规则基线完成一次严格配对的小规模诊断。
6. 报告主要失败阶段、证据边界，以及下一轮唯一优先 Goal。

本轮允许得出“冻结策略无法适应这些场景”。
不得把工程代理模型的实验完成写成真实海况验收通过。

## 二、工作基线与冻结资产

项目仓库：
/home/wlsea1/quadcopter_waypoint

以以下提交为新工作基线：
15c1c120e20a5a18161cba6346e5b24af0e14226

创建或复用干净的隔离工作树，建议分支：
feat/landing-v2-sea-deck-gap-v1

实际检查 HEAD、分支、工作树和祖先关系，不能只相信 worktree 创建接口返回的 baseRef。不要覆盖已有修改，不重置其他工作树，不修改另一个 MPC 仓库。

冻结检查点：
support_load_ppo_v1/fixed/u020.pth

SHA-256：
1dc03e8b91227b6ab3c5fe60fbe347363e39e8be18b053c881f815bcd8d34b56

从已有 manifest 查找检查点实际位置，验证文件、模型和 actor RMS 身份。文件缺失或严格加载不兼容时，记录 BLOCKED_CHECKPOINT；不得随机初始化、重新训练、修改权重或使用宽松加载代替。

优先读取：

- docs/RL_PROJECT_FINAL_RESEARCH_TARGET.md
- docs/landing_v2/stage_confirmation_v1.md
- docs/landing_v2/real_state_replay_v1.md
- docs/sea_state_benchmark.md
- benchmarks/sea_state/profiles.yaml
- configs/landing_v2/profiles.yaml
- source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/motion.py
- source/quadcopter_waypoint/quadcopter_waypoint/utils/sea_state_motion.py
- source/quadcopter_waypoint/quadcopter_waypoint/utils/sea_state_profiles.py
- source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env.py
- scripts/landing/method_value_v1.py
- scripts/landing/stage_confirmation_v1.py

历史阶段结论保持原样。当前入口可以增加带日期的状态说明，不改写历史报告中的实验结果。

## 三、先完成目标与模型审计

### 3.1 同步当前目标

更新 docs/RL_PROJECT_FINAL_RESEARCH_TARGET.md，清楚区分：

- 最终目标：真实海况下的移动船舶甲板。
- 当前候选方法。
- 本轮范围：工程代理模型下的随机船舶运动诊断。
- 尚未完成的证据：目标船舶与作业域、真实状态回放、实际 PX4 闭环、硬件及海上验证。

不得自行指定“目标海况等级”“目标船型”或“目标实机能力”。没有项目依据的字段写 UNKNOWN，并指出需要什么证据才能确定。

### 3.2 建立模型来源与缺口清单

核对并记录：

- v2 当前是否仍为独立正弦运动；
- 历史 JONSWAP、船体响应、解析导数、幅度缩放的实现；
- 波向、船艏向、航速、频率和相位的定义；
- 船体参考点、甲板参考点、甲板目标点的关系；
- 六自由度中哪些是波浪响应、哪些是恒定运动、哪些未建模；
- encounter frequency、风、船体绕流、传感误差是否建模；
- 当前仿真飞行器与目标部署飞行器之间的尺度和动力学缺口。

现有二阶 surrogate response 只能标记为工程代理模型。
恒定 x/y 平移与 yaw=0 不能被写成完整六自由度航行船舶模型。

优先清点仓库已有资料，再有限核对公开一手来源：
- https://www.fossen.biz/MSS/
- https://www.orcina.com/webhelp/OrcaFlex/Content/html/Vesseltypes,RAOs.htm

公开来源核查最多覆盖 3 个候选模型或数据集。记录来源、版本、许可、船舶/工况、坐标和幅相约定、可用文件及缺口。找到高等级数据时先登记，不自动扩大本轮实现范围或替换已冻结实验矩阵。

没有合格 RAO、目标船模型或实测轨迹时，继续完成下述 surrogate 诊断，同时保留：
REAL_SEA_SCENARIO_QUALIFICATION=BLOCKED_MODEL_DATA

## 四、最小接入与运行资格

### 4.1 复用现有模块

复用 sea_state_motion.py 中已有的波谱、响应、合成和解析导数，不重新实现一套海况框架。

为 v2 增加明确的随机运动入口，保持旧 profile 继续走原运动路径。不得改变历史 Sea-State benchmark 的定义。

保持以下合同：

- 39D 因果观测及原有字段语义；
- 4D action；
- 冻结策略与 actor RMS；
- Reference Adapter、Supervisor、奖励及成功判据；
- 10 s 期限；
- 已资格化的 CPU 物理后端；
- physics_dt=0.01 s，policy_dt=0.04 s；
- sensor_emulated，20 ms 延迟，无额外噪声注入；
- 现有飞行器、接触几何和控制限制。

不向 actor 或规则基线提供未来波列、未来甲板状态、波谱参数、真实接触判据或离线标签。

### 4.2 验证运动与参考点一致性

针对新增路径验证：

- 相同 seed 和配置可重建相同波列；
- pose、线速度、角速度来自同一运动定义；
- Euler rate 与角速度的转换正确；
- 船体参考点到甲板目标点的旋转与平移正确；
- 足点与甲板目标点两侧的 omega×r 正确；
- 物理相对速度 u_D 与旋转系位置导数 e_dot_D 不混用；
- reset 后时间、首帧位姿、速度和观测一致；
- 甲板运动无意外跳变，几何不穿越地面。

纯解析检查不需要启动 Isaac。
增加或运行能够检出上述错误的定向测试，不按测试数量验收。

### 4.3 建立本轮独立资格清单

旧 method_value/stage_confirmation 的 qualified_source 检查和冻结 manifest 保持原样。

为本轮新增入口建立独立的资格清单，绑定：
- 代码与配置 hash；
- checkpoint/schema/RMS 身份；
- 定向检查结果；
- 物理资格检查；
- 旧工况锚点对照结果；
- 本轮实际后端、解释器和依赖版本。

不能简单删除旧 guard、忽略 source mismatch，或仅把当前 SHA 填入清单就宣布资格通过。

正式评估前冻结本轮资格证据和源代码。冻结后若修改执行相关代码或配置，必须重新判断受影响的资格，不得将修改前后的结果混为一批。

## 五、本轮预登记实验

### 5.1 默认工程诊断场景

本轮固定使用已有 nominal_stochastic 的波谱与 surrogate response 参数：

- Hs：0.18–0.30 m；
- Tp：3.8–5.8 s；
- gamma：2.5–4.0；
- 24 个频率分量，0.05–0.80 Hz；
- 其余响应参数从该 profile 及其默认配置完整展开后冻结。

以上只是沿用工程模型输入，不是已验证的目标实船海况。

建立 3 个诊断 cell，仅改变模型中的相对波向参数：
0°、45°、90°。

明确该角度表示波浪传播方向还是来向，以及相对于哪根船体轴。不能在没有约定的情况下给它们贴“迎浪/顺浪”的标签。

共同设定：
- 平均平移速度沿世界 +x 为 0.15 m/s；
- 平均 yaw=0；
- 甲板目标点 xy=[0.04, -0.03] m；
- 其余初始条件和坐标放置沿用 v2 的明确规则。

这些设定只用于本轮诊断，不代表真实船舶航行适用范围。

每个基础 seed 先生成并序列化一份共同波列，包括：
Hs/Tp/gamma、频率、幅值、相位。

三个波向由该共同波列派生，不能只依赖“传入相同 seed”来假定波列一致。

沿用历史 envelope 和缩放规则，保存每个 seed、每个 cell、每个响应自由度的缩放因子，以及缩放前后的运动统计。
若不同方向触发不同缩放，结果只能解释为受 envelope 约束的场景差异，不宣称是纯波向因果效应。
不得根据策略表现再次缩放。

### 5.2 方法与场景配对

仅比较：
1. 冻结 u020；
2. 现有规则基线。

正式实验：
3 个 cell × 8 个基础 seeds × 2 方法 = 48 个正式槽位。

从 62000 起选择首个未用于既有相关实验的连续 8 个 seed，清点后将实际列表写入 manifest。不得运行后换 seed。

同一个 cell/seed 的两个方法必须具有相同的：
- 波列及实际运动配置；
- 初始机体和甲板状态；
- 目标点；
- 传感延迟和其他输入条件。

保存配对指纹；指纹不一致的槽位不能进入严格配对汇总。

三个 cell 共享 8 组基础波列。分别报告每个 cell 的 8 对结果，不把汇总 24 对当成 24 个独立海况样本。

### 5.3 旧工况锚点

在正式实验之前，运行 8 个锚点槽位：

- h090：seed 60000、60001；
- tilt5：seed 60039、60049；
- 每个 seed 分别运行 u020 与 rules。

旧工况继续使用原 motion 路径。

从提交 7b633dc65ec20d74c32d81bb2656f9869fe482f1 的冻结账本提取同 seed、同方法预期；运行前冻结比较项与数值容差。

至少核对：
- 终止类别与成功/失败；
- 已有账本支持的首触及承载/接管时序；
- 期限；
- 关键坐标、观测和参考合同。

容差依据既有资格标准与采样分辨率确定，不能看完结果后放宽。
历史上的策略失败本身不是回归失败；核对的是能否复现其已知行为。
旧证据不存在的字段标记 NOT_AVAILABLE，不伪造逐步历史。

出现无法解释的控制链差异时，不启动正式新场景评估。

### 5.4 硬预算

全轮最多：
- 48 个正式槽位；
- 8 个锚点槽位；
- 4 个技术尝试，合计覆盖物理资格检查、smoke 和技术性重试。

总尝试上限：60。
总 policy transitions 上限：15,000。
总实际物理采样上限：64,000，包含初始化、reset 中的实际推进、资格检查和重试。

正式评估采用单环境、CPU、headless。禁止预算外批量试跑。

技术性重试只能用于有证据的基础设施故障，原尝试和消耗仍保留。策略失败不能重试或替换。
未消费的预算不能转为调参、难度搜索或更多有利场景。

PPO、BC、teacher、新 checkpoint 搜索均为 0。
本轮不启动此前提出的 288 回合 stage 专项比较。

## 六、指标与差距判断

每个槽位至少保留：

- 是否首触；
- 是否建立真值定义的持续承载；
- 是否完成；
- 终止原因和失败阶段；
- 首触时间；
- 估计接触、qualified support、真值承载和 supervisor 接管时序；
- 期限余量；
- 甲板有效区域越界；
- 参考饱和、跟踪误差；
- 已有采样定义下的峰值力；
- 实际运动统计及缩放因子；
- transition 和物理采样消耗。

失败全部进入账本。
无接触的力指标标记为不适用，不能填 0 后用于证明减载。
力峰值必须注明采样分辨率，不称作连续时间真实冲击峰值。
本轮不作方法优势、可靠性或真实海况成功率的确认性结论。

按证据区分主要瓶颈：

1. 初始接近或相对跟踪不足；
2. 甲板运动需求与飞行器/参考限制不匹配；
3. 首触或承载识别时序不一致；
4. 首触后的保持、卸载或接管失败；
5. 10 s 期限与所需过程不匹配；
6. 模型或数据不足，无法判定。

不要把相关性写成已证实的原因，不以本轮小样本自动调整控制器、stage、期限或判据。

## 七、交付物与复算

建议新增：

- docs/landing_v2/sea_deck_gap_v1.md
- benchmarks/landing_v2/sea_deck_gap_v1/goal.md
- benchmarks/landing_v2/sea_deck_gap_v1/manifest.json
- benchmarks/landing_v2/sea_deck_gap_v1/model_sources.json
- benchmarks/landing_v2/sea_deck_gap_v1/qualification.json
- benchmarks/landing_v2/sea_deck_gap_v1/summary.json
- benchmarks/landing_v2/sea_deck_gap_v1/commands.md
- scripts/landing/sea_deck_gap_v1.py
- 与新入口及运动路径对应的定向测试

保存完整尝试账本、必要轨迹和图；允许压缩。
大文件遵循项目已有存储规则，并提供实际位置与 hash。

commands.md 必须给出实际可执行的：
- 定向检查命令；
- 资格和锚点检查命令；
- 正式执行命令；
- 仅从已保存账本重新生成汇总和图的命令。

验证汇总可从原始账本重建。不要为验证汇总再次运行物理实验。
新脚本必须依据工件与完成标记判断运行状态，不能只依赖 Kit 进程退出码。

对既有 real_state_replay_v1 的采集清单，只补充本轮明确需要的船舶、海况、航速航向、甲板点位与模型来源字段；复用已有回放接口，不另造回放框架。

## 八、停止条件与最终报告

以下情况停止正式评估，保存明确阻塞证据：
- 权重缺失或身份/严格加载检查失败；
- 坐标、导数、reset、配对或几何检查失败；
- 锚点出现无法解释的变化；
- 无法可靠记账；
- 达到任一预算上限。

缺少真实船舶模型或实采数据，不阻止完成明确标记的 surrogate 诊断；也不能因此升级真实验收状态。

最终分别报告：
- GOAL_STATUS；
- SOFTWARE_DELIVERY；
- SCENARIO_EVIDENCE；
- REAL_SEA_SCENARIO_QUALIFICATION；
- FROZEN_POLICY_DIAGNOSTIC；
- REAL_REPLAY；
- PX4_CLOSED_LOOP；
- ENGINEERING_VALUE；
- FINAL_METHOD。

若没有新增相应独立证据，继续保留：
REAL_REPLAY=BLOCKED_DATA
PX4_CLOSED_LOOP=NOT_RUN
ENGINEERING_VALUE=UNRESOLVED
FINAL_METHOD=NOT_COMPLETE

不得把本轮仿真中完整的 39D 观测写成实采 39D 已验收。

最终答复必须包含：
1. 本轮完成与阻塞情况；
2. 场景证据等级和适用边界；
3. 两种方法按 cell 的结果及主要失败阶段；
4. 实际预算、所有额外尝试和检查点身份；
5. 复算命令、工件路径和提交 SHA；
6. 由本轮证据支持的下一轮唯一优先 Goal。

仅提交到本地隔离分支，不推送、不合并。