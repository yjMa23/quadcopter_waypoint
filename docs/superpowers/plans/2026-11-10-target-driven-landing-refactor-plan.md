# Target-driven Hierarchical Landing v2 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement sequentially; independent review may use superpowers:requesting-code-review. Use test-driven-development and verification-before-completion for code changes. Steps use checkbox (`- [ ]`) syntax. The user already selected Codex execution: do not ask again whether to execute, and do not replace this plan with another plan.

**Goal:** 重建直接面向移动旋转甲板、三维相对速度+连续阶段、真实PX4低层复用的主实现；完成组合式CPU参考环境、估计/真值分离、参考可行性、移动旋转基线、有界学习实验和尽早的SITL接口验证。

**Architecture:** 新任务直接继承 DirectRLEnv，不继承历史着陆Env/EnvCfg；以小型纯函数和状态组件复用可靠数学、甲板驱动与native reset。训练、规则基线、评价、部署使用同一个状态/参考合同；SDK/物理真值和控制可用估计隔离。旧ReferenceLoop-v1冻结为可回退对照。

**Tech Stack:** 当前Isaac Sim 5.1 / Isaac Lab 2.3.2 / PyTorch / rl_games环境；不自动升级。标准PPO不重写。PX4/ROS2按发现的实际版本锁定。Python新增/修改函数写准确英文docstring。

**Spec:** `docs/superpowers/specs/2026-11-10-target-driven-landing-refactor-design.md`（先完整阅读）。这是本计划的权威设计；发生小型实现选择时记录决策继续执行，不扩大研究范围。

## Global Constraints

- 项目 `/home/wlsea1/quadcopter_waypoint`；已知起点 `feat/cpu-reference-landing-loop` / `ab8505b`，执行前再次核对。
- 新分支 `refactor/target-driven-hierarchical-landing-v2`，原地开发；不得hard reset/force checkout/自动stash用户修改。
- 本次允许结构性重构、独立新版奖励/控制参考/任务期限语义；禁止偷偷改旧benchmark结果或把旧成功率移植到新任务。
- 最终RL输出为3D甲板相对接触点速度+连续stage；不是candidate selector，不直接输出电机、wrench或姿态。
- 第一版 physics/controller=100Hz，policy=25Hz；新任务10s是任务内在deadline，观测含remaining time，deadline为terminated。
- evaluation阈值与0.12s支持/0.40s卸载/1s保持先从旧版本显式移植，不为通过而放宽；配置集中、指纹入manifest。
- 不修改共享Isaac/active-adaptation环境；项目隔离依赖或现有容器可用。禁止sudo/system升级、真实硬件解锁/飞行/电机输出。
- 保留`ab8505b`及历史资产可追溯性；没有明确授权的远端不连接，不猜旧主机地址，不上传checkpoint到公共服务。
- 完成本轮后提交，不自动合并、不推送。技术bug不以“写BLOCKED文档”代替修复；真实外部依赖缺失单独报告，不伪造PASS。

## Review Focus

1. 点/坐标/角速度合同：目标偏心、机体转动、甲板旋转、q/-q和ENU/FLU→NED/FRD。由T2行为测试覆盖。
2. 真值泄漏：接触真值/未来轨迹改变不能直接改变估计器/actor/接管；控制假阳性必须被独立评价识别。由T3/T6测试覆盖。
3. 物理时间：每个已完成子步消费一次、末子步/自动reset不遗漏，部分reset不推进其他环境。由T4/T6覆盖。
4. 终止与恢复：内在deadline无bootstrap，外部截断用terminal next observation；模型/RMS/优化器/控制记忆保存语义明确。由T6/T8覆盖。
5. 声明漂移：rules成功不是RL成功、CPU不是GPU资格化、mock不是SITL、仿真卸载不是已部署PX4接管。由T1/T5/T9交付检查覆盖。

## 任务图与授权终点

`T0 -> T1 -> T2 -> T3 -> T4 -> T5 -> T6 -> T7 -> T8 -> T9`。
T1的真实SITL预检可与纯数学任务并行，但同一源码和物理进程不得多人同时写/跑。默认顺序执行。

本轮不是只做文档和静止BC。授权完成T0–T9，包括**移动/旋转试验与有预算学习**。真实PX4依赖不可用时继续CPU实现，但相关验收为NOT_RUN；未实现的真实部署必须留作明确里程碑。未来实机/大规模GPU/完整论文实验不自动开启。

## 文件职责地图

所有路径相对项目根。`P=source/quadcopter_waypoint/quadcopter_waypoint`。

新增 `P/landing_v2/`（纯逻辑尽量不导入Kit/ROS）：
- `contracts.py`：有单位/时间戳/坐标的typed records、schema与语义版本。
- `geometry.py`：目标/底部点运动学、参考点转换。
- `motion.py`：轨迹profile与物理目标时钟，复用旧数学/driver。
- `observation.py`：因果SensorPacket、StateEstimate、schema encoder。
- `reference.py`：动作解码、接触点补偿、完整参考限幅、终端可行性协调。
- `supervisor.py`：只读估计的接管与安全状态机。
- `evaluator.py`：只读真值的物理时间评价与终端快照。
- `reward.py`：独立新版奖励。
- `baselines.py`：公开输入的规则/固定阶段基线。
- `training.py`、`checkpoint.py`：维数自适应、标准PPO注册与版本化导出/恢复。
- `backends/isaac.py`：物理state读写和低层surrogate边界。
- `backends/px4.py`：纯消息映射与SITL桥接，ROS导入局部化。

新增 `P/tasks/direct/ship_landing_v2/{__init__.py,env.py,env_cfg.py,agents/rl_games_ppo_cfg.yaml}`。
任务ID `Isaac-Quadcopter-ShipLanding-Hierarchical-Direct-v2`。

新增 `scripts/landing/{run.py,train.py,collect_teacher.py,train_bc.py,check_runtime.py,check_px4.py}`；用一个`run.py`承担baseline/checkpoint/eval/video，不再为每个诊断创建入口。
新增 `configs/landing_v2/{profiles.yaml,reward.yaml,control.yaml,experiment_pilot.yaml}`，若现有Hydra配置能承担同一职责则复用，必须保留最终解析后配置。
新增 `tests/landing_v2/test_{geometry,state_sources,motion,reference,lifecycle,task,reward,training,px4_contract}.py`，每个文件按行为组织，不规定测试数量。
最终文档只维护当前目标、`docs/landing_v2/README.md`、`docs/landing_v2/acceptance.md`、执行清单，不再扩展一串Diagnosis-N。

## T0 — 固定基线与档案边界

**Files:** 当前设计/计划、`README.md`、`docs/RL_PROJECT_FINAL_RESEARCH_TARGET.md`、`docs/archive/rl_research_target_2026_09_12.md`、`docs/landing_v2/README.md`。
**Consumes:** 用户新目标、实际Git状态。
**Produces:** 新分支、不可混淆的旧基线引用、迁移清单。

- [ ] 检查git status/log/diff和指令。只存在本次设计/计划/Prompt时纳入文档提交；其他改动保留并记录，不擅自删除。
- [ ] 从实际包含ab8505b的HEAD创建/复用新分支。创建本地`archive/reference-loop-v1-ab8505b` tag指向该旧commit；tag已存在先校验，禁止force。
- [ ] 原样归档旧目标，再更新当前目标：连续速度/stage分层RL、终端协调、视觉估计、真实PX4；原S7/M2只是历史，不作为新任务阶段名。
- [ ] 列迁移清单：KEEP/PORT/REPLACE/ARCHIVE及原文件。旧任务先不搬物理路径，保留显式历史入口；新主线禁止依赖历史Env类。
- [ ] 提交 `docs: freeze hierarchical landing v2 target and migration boundary`。

## T1 — 尽早固定 PX4 部署合同，先做小试验

**Files:** `P/landing_v2/contracts.py`、`P/landing_v2/backends/px4.py`、`scripts/landing/check_px4.py`、`tests/landing_v2/test_px4_contract.py`、`docs/landing_v2/px4_contract.md`。
**Interfaces:** `ReferenceCommand`包含time_s、mode、v_enu_mps、a_ff_enu_mps2、heading/yaw_rate、valid_until；`encode_px4_command(command, frame_contract)->dict`不依赖ROS。`mode`必须唯一，不能同时输出相互冲突控制模式。

- [ ] 查已连接工作区/已授权目录和`/opt/ros/humble`、现有docker镜像/权限；读取PX4/px4_msgs真实版本及机体参数。有现成MPC接口时只读复用合同，不修改另一个仓库。
- [ ] RED：ENU速度[1,2,3]→NED[2,1,-3]；机体FLU/FRD转换；velocity模式position=NaN；过期消息拒绝；不混发velocity和attitude；只允许明确localhost SITL端点。
- [ ] 实现Route A消息转换与心跳/生命周期，按实际固件核对字段。实际机型参数缺失则标SIM_MODEL_ONLY。不得把牛顿直接当归一化推力。
- [ ] 现成SITL可用时做hover、xy/z速度阶跃、变化率/加速度前馈、短时丢流和安全退出；记录ULog/实际状态与消息。仿真机体和Isaac机体不同则禁止直接做数值“同机体响应等价”结论。
- [ ] 缺SITL时最多进行一次已授权隔离环境恢复/现有容器启动尝试，不system安装，不用mock宣称真实验证；输出精确缺件和可执行入口，继续T2。后续T9重试一次即可。
- [ ] 本任务不要求移动甲板实机；目的是在长训前暴露消息/控制层/限幅/接管边界。
- [ ] 执行定向测试并提交 `feat: define tested PX4 reference contract and SITL probe`。

## T2 — 统一参考点、动作、观测和期限协议

**Files:** `contracts.py`、`geometry.py`、`tests/landing_v2/test_geometry.py`。
**Interfaces:** `contact_state(body, deck, r_bf, r_dc)->ContactState`；`relative_action_to_body_reference(estimate,u_d)->Tensor[N,3]`；`ObservationSchema`从有序字段定义产生dim/hash；所有向量shape/device/dtype明确。

- [ ] RED：静止/纯平移/纯旋转；偏心目标；body foot rotational correction；旋转坐标误差导数；q/-q等价；目标偏置换单位不被静默接受。
- [ ] 实现设计§4.2的公式。例：甲板omega=[0,0,1]、r=[0.1,0,0]产生[0,0.1,0]速度；body omega=[0,1,0]、r_bf=[0,0,-0.035]时，零相对foot速度应补偿body点的+0.035 x速度。
- [ ] 动作前三维采用foot相对目标点物理速度，第四维连续s；原动作/阶段滤波器的可靠纯函数可复用，但合同与限幅版本重新命名。
- [ ] 冻结schema字段及encoder，不硬编码42或自动补零加载旧模型；加入remaining time、有效位和年龄。除target点相关常量外不输入轨迹相位/未来真值。
- [ ] 期限10s为MDP内在deadline，记录语义变化；不延长deadline来让mixed失败消失。
- [ ] 定向测试通过，提交 `feat: unify contact-point motion and deployment observation schema`。

## T3 — 分离控制用估计和评价真值

**Files:** `observation.py`、`supervisor.py`、`tests/landing_v2/test_state_sources.py`。
**Interfaces:** `ObservationProvider.update(packet, now)->StateEstimate`；`ObservationEncoder.encode(estimate,memory,remaining_s)->Tensor[N,D]`；`ContactEstimator.update(estimate,imu,applied_command,dt)->ContactEstimate`。TruthSnapshot不在这些签名内。

- [ ] RED：改变TruthSnapshot但保持SensorPacket不变时，encoder/接管结果必须不变；延迟数据只使用已到达样本；未来timestamp拒绝；丢帧/无效位后不能使用NaN产生动作。
- [ ] 实现`ideal_state`（明确oracle-state标签，仅迁移对照）与`sensor_emulated`（因果采样、时间戳、延迟和噪声接口）。无噪声的emulator仍不能借用真实contact位。
- [ ] 以几何接近、估计相对运动和可用IMU/推力残差构造最小接触估计器；阈值在预登记dev案例校准，保存假阳性/漏检/检测延迟。不引入完整视觉算法或神经网络接触模型。
- [ ] Supervisor仅依赖估计状态和有限控制记忆，支持可恢复条件下的减小承诺/退出；接管不覆盖真值评价。接管后动作authority显式标零，异常处置有上限，不添加无限重试。
- [ ] 准备实际ArUco/飞控状态映射接口说明，说明缺少哪些传感器/机体参数，不伪造已完成视觉接入。
- [ ] 定向测试通过，提交 `feat: separate causal deployment state from truth-only evaluation`。

## T4 — 轨迹、物理驱动、reset 的无继承移植

**Files:** `motion.py`、`backends/isaac.py`、`tests/landing_v2/test_motion.py`、`configs/landing_v2/profiles.yaml`。
**Interfaces:** `DeckTrajectory.sample(t,params)->pose_wxyz,twist_w`；`DeckDriver.reset(ids,pose)`与`advance(dt)->target`；`read_truth()->TruthSnapshot`。运动生成器不写物理，driver不判成功。

- [ ] 先写迁移/回放测试，对照原始六场景和已验证native reset行为；不要重新猜kinematic target方案。
- [ ] 复用`deck_kinematic_motion.py`和`physical_deck_attitude_math.py`，移植CPU driver、full-view target buffer、索引reset及实际readback；旧模块继续可用。
- [ ] 新增roll/pitch/yaw与偏心目标组合profile，按设计§5限制幅值/频率/初始状态，采样轨迹同时检查导数界和甲板地面净空。
- [ ] 明确真实碰撞geometry、foot proxy、评估penetration的差别；记录Crazyflie模型和底部偏置，不为了PASS改摩擦/质量。
- [ ] 验证乱序部分reset `[15,1]`、未选行不变、全局时间不推进、重复reset、真实分离；仿真控制步的最后样本不丢失。
- [ ] CPU参考通过；GPU原候选单独记录能力，不用CPU标识遮盖GPU失败。
- [ ] 提交 `refactor: extract deck motion and qualified physics reset driver`。

## T5 — 可执行参考和终端协调，而不是重新打开姿态SLERP

**Files:** `reference.py`、`backends/isaac.py`、`supervisor.py`、`control.yaml`、`tests/landing_v2/test_reference.py`。
**Interfaces:** `ReferencePlanner.step(action,estimate,memory,dt)->ReferenceCommand`；`TerminalCoordinator.coordinate(command,estimate,limits)->AppliedReference`；surrogate接受与PX4 Route A同语义的velocity/accelerationFF，而不是只接一个诊断q覆盖值。

- [ ] RED：完整world reference包括omega×r在限幅内；限幅比例/拒绝原因可追踪；零加速度hover与任意强制大倾角请求不能同时被宣称精确可行；阶段变化有界且可逆（接管前）。
- [ ] 保留飞行速度跟踪优先级，用最终可执行加速度推导推力方向；终端姿态接近作为受约束目标，不承诺任意倾角跟踪。禁止任意姿态SLERP配不相容推力。
- [ ] surrogate内环按100Hz当前状态工作，避免25Hz算出的姿态在4个物理步内错误冻结；显式处理前馈和参考变化率，仍只是surrogate而非PX4复制品。
- [ ] 做两个可复现的无PPO场景：缓慢倾斜且平移可兼容；倾角/平移目标冲突。分别应改善可行姿态误差/保持有界，或明确约束/等待而非虚假成功。
- [ ] 如果Route A在预定范围确有可行性/SITL反证，记录决策后才做最小Route B实验模式；不允许agent自行暗换到直接力矩策略。没有证据则保持单一路线。
- [ ] CPU卸载真wrench与PX4实际接管分别记录：v_ref=0不等于电机停转，仿真wrench缩放不等于部署。SITL未验证的终端接管不能标PASS。
- [ ] 定向测试通过，提交 `feat: coordinate feasible landing references and explicit terminal authority`。

## T6 — 直接继承 DirectRLEnv 的新主任务与独立评价

**Files:** `tasks/direct/ship_landing_v2/{env.py,env_cfg.py,__init__.py}`、`evaluator.py`、`tests/landing_v2/test_lifecycle.py`、`test_task.py`。
**Interfaces:** 标准`env.reset()/env.step(action)`；`info['episodes']`是reset前快照；`get_debug_state()`只用于验收，不作actor输入；`LandingEvaluator.consume(sample_id,dt,truth,applied_actuation)->events`。

- [ ] 新Env/EnvCfg直接继承DirectRLEnv/DirectRLEnvCfg，不从旧任务继承、不调用旧Env方法。允许从旧源码复制必要scene构建后简化，不建立旧Env的隐藏实例。
- [ ] 保持正式`env.step`控制物理循环；runner不得手动调用私有step/dones或改参考。尽量复用已验证“前子步消费+末子步补齐”方式，不复制整份SDK step，不改共享SDK。
- [ ] RED：真值安全支持0.11s不确认，0.12s确认；卸载最后样本不能同时计入保持；保持最后一步fatal优先；false contact estimate导致早卸载时真值裁判不能成功；重复/乱序sample处理正确。
- [ ] 将估计Supervisor与真值Evaluator分开实例和参数来源。暂存受控卸载过程不得直接由真值裁判启动。
- [ ] 1/16-env各10轮reset、256普通policy step、成功/失败/deadline自动reset；新剩余时间归零，原episode快照不被reset污染。
- [ ] deadline `terminated=True`且bootstrap0；外部中断`truncated=True`并使用terminal-observation。测试实际rl_games wrapper/return，不仅检查done布尔；如官方默认近似不符合合同，在项目wrapper中最小修正并记录，不能改算法库。
- [ ] baseline rollout显示partial/full reset后控制估计、传感器队列和参考历史均独立。
- [ ] 提交 `refactor: build composition-based hierarchical landing environment`。

## T7 — 独立奖励、公开基线与统一评价入口

**Files:** `reward.py`、`baselines.py`、`configs/landing_v2/{reward.yaml,experiment_pilot.yaml}`、`scripts/landing/{run.py,check_runtime.py}`、`tests/landing_v2/test_reward.py`。
**Interfaces:** `reward_from_transition(truth_before,truth_after,events,applied_reference,dt,cfg)->reward,terms`；`baseline(obs)->action`只接受公开字段；`run.py --policy rules|checkpoint --profile ...`统一写manifest/episodes/metrics。

- [ ] RED：同一物理轨迹只改stage不能增加几何进展；关闭姿态引导不使接触精度/角速度奖励消失；接管后无效动作不能改变物理或reward；成功/失败bonus只发一次。
- [ ] 按设计§4.6实现最小奖励，初始terminal值80/-30，完整公式/单位/数值在训练前冻结。物理阈值不随reward改动。几何近接触权重不可由s自选。
- [ ] 同场景运行成功规则、等待不落、明确失败、终端接管四种回报核对；只在证据显示目标矛盾时修正一次reward，保存前后结果。
- [ ] 将旧规则的可用逻辑移植到新encoder，无私有状态访问；另给固定阶段baseline。规则不是全部场景oracle，失败完整记录。
- [ ] 旧easy三profile×145/146/147对照；新增approach_static/moving_warm/rotating_warm/combined_warm各32验证episode。新moving/rotating至少要有真实可执行成功样例方可称任务能力成立；不能仅加profile文件。
- [ ] 统计run_completed/agent_success/qualification分开，某些episode失败不表示运行器崩溃。限定每个env采样配额，避免只收集先完成的成功回合导致异步偏差。
- [ ] 输出触地位置/速度/角度/角速度、冲击、估计接触错误、阶段变化、authority接管比例、饱和、恢复/等待/任务时间。压缩逐步trace，只对选定episode存视频；train模式不逐子步.tolist()。
- [ ] debug/eval/train日志开关切换不能改变动作、轨迹或成功。保存实际失败case，不筛成100%成功。
- [ ] 提交 `feat: freeze landing v2 reward and public baseline evaluation`。

## T8 — 真正的移动旋转任务学习pilot（有限预算）

**Files:** `landing_v2/{training.py,checkpoint.py}`、`agents/rl_games_ppo_cfg.yaml`、`scripts/landing/{train.py,collect_teacher.py,train_bc.py}`、`tests/landing_v2/test_training.py`。
**Consumes:** T7冻结任务、验证场景和reward配置；T2 schema；T1/T5控制合同。
**Produces:** 新维度策略、完整训练记录、独立episode评价和checkpoint恢复证据，不是保证学会的承诺。

- [ ] 先验证新launcher实际启动；维数由schema得到，不复用42D固定构造。显式按task版本分派agent，不能让旧`hasattr(env,'contract')`把v2误送入v1 audit。
- [ ] RED：错误obs/action/control版本拒绝；同语义跨device推理应允许显式迁移；resume要求reward/optimizer兼容，eval允许声明OOD场景但记录差异，不能因profile分布变化而误判网络不兼容。
- [ ] 标准rl_games PPO，64-64作为起点，不改算法。保存model/RMS/optimizer/epoch/frame/RNG以及完整配置；动作往返在CPU逐元素一致、跨设备用提前声明容差。控制/传感器运行状态是否恢复必须明确，不声称整段轨迹位级续接。
- [ ] 解开新agent的CPU learner硬限制；CPU physics + CUDA learner只作一次功能/吞吐测量，选实测更合适的设备，不能因此宣称GPU physics通过。
- [ ] 新教师数据只来自新公开基线动作。最多256完整采集尝试，包含moving/rotating；失败轨迹保留，BC主要使用成功飞行控制段，接管后动作不计监督损失。数据按episode/场景拆分，不混入验证seed。
- [ ] BC最多30epochs；保存选模依据及闭环结果。BC若不能闭环，只做一次定位与修复，不把离线MSE当成功。
- [ ] scratch-PPO和BC-init-PPO各用训练seed42/43，每run最多500updates，N16/H24/minibatch384；每100updates验证。总PPO上限768000 transitions，失败重试也计入；不自动无界长训。
- [ ] 用渐进profile schedule从approach_static到moving_warm/rotating_warm/combined_warm；固定schedule写manifest，各对照采用相同课程。静止阶段最多占首次预算20%，不得全部预算花在静止BC后宣称目标方法成立。新profile没有可执行证据时不盲训，而是交付具体可行性失败。
- [ ] dev145/146/147只回归；训练场景1000–1127、验证2000–2031；测试3000–3063不接触。训练seed与场景seed分开。
- [ ] 在相同控制器/监督器下比较规则、fixed-stage、learned-stage。stage消融通过动作接口实施，不改环境私有状态。报告神经网络的实际成功、何时减小/增加承诺，不将滤波后的规则阶段叫学习能力。
- [ ] 临界一项：记录接管前/后的样本占比和reward，确认策略确实影响接近/下降/承诺。成功不能全部来自隐藏脚本。
- [ ] 不确定性如实报告；2个训练seed仅pilot，不是最终论文统计。结果不足时结束预算并记录具体学习现象，不修改标准凑成功。
- [ ] 提交 `experiment: evaluate bounded moving-rotating landing policy learning`。

## T9 — 一次复核、清理主线与交付

**Files:** `docs/landing_v2/{README.md,acceptance.md}`、`README.md`、新测试入口、`benchmarks/landing_v2/<run_id>/manifest.json`。

- [ ] 一次执行新主线unit/runtime/learner suite、旧CPU reset与旧GPU smoke兼容检查，完整历史pytest执行一次并独立报告缺资产失败。重构测试按作用域命名，不隐瞒未运行范围。
- [ ] 原历史asset从已授权通道可达则核验hash恢复；不可达标EXTERNAL_DEPENDENCY，不造假、不阻塞新任务scratch训练。
- [ ] 复核PX4 SITL：可用则重放与最终reference合同一致的一组序列；消息mock与实飞控结果分列。仅有surrogate时deployment_gate=NOT_RUN。
- [ ] 对主线依赖做实际import graph检查：新任务无旧Env链依赖，训练不必导入所有历史诊断。旧source结构锁定测试移至legacy job/归档范围；行为和历史证据不得简单删除。
- [ ] 检查文档权威入口只剩一个当前目标；旧S7/机会选择器目标有历史标记。删除本轮产生且无用途的临时模块；不批量清空旧报告/数据。
- [ ] 新训练日志、tensorboard、大CSV/视频默认进入ignored outputs/logs；Git仅提交配置、摘要、hash、复现命令和必要小型证据。不重写已有Git历史或删除唯一checkpoint。
- [ ] review一次全branch差异，重点核查真值泄漏、参考点公式、finite horizon、终端安全、scope声明；没有独立review工具时明确自审，不编造独立审查。
- [ ] 最终表分列architecture/CPU physics/reset/observable contract/control feasibility/baseline/learned-policy/PX4/GPU/legacy-assets；附实际命令、seed、数据预算、成功和失败视频。
- [ ] 分阶段提交全部已验证修改，确认git status；不合并、不推送。结果不能写“RL完全完成”，除非移动旋转策略与真实部署证据都支持。

## 正式命令接口约定（T1/T7/T8实现后必须实际运行并记录）

```bash
cd /home/wlsea1/quadcopter_waypoint
export TASK_PY=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
export PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint"
export PYTHONNOUSERSITE=1

# 以下是待实现CLI的验收约定，不是当前已经存在的脚本。
"$TASK_PY" -m pytest -q tests/landing_v2
"$TASK_PY" scripts/landing/check_runtime.py --headless --device cpu --num-envs 16 --output-dir outputs/landing_v2/runtime
"$TASK_PY" scripts/landing/run.py --headless --device cpu --profile rotating_warm --state-source sensor_emulated --policy rules --num-envs 16 --episodes 32 --output-dir outputs/landing_v2/rules_rotating
"$TASK_PY" scripts/landing/train.py --headless --sim-device cpu --learner-device cpu --experiment configs/landing_v2/experiment_pilot.yaml --output-dir outputs/landing_v2/pilot
# check_px4可使用已source ROS2的独立解释器，不强制在Isaac venv安装ROS。
python3 scripts/landing/check_px4.py --mode contract --output-dir outputs/landing_v2/px4_contract
```

## 防止再次无限迭代

- 单个代码bug循环：复现→最小修复→定向回归；只有共享根因已变才新增实验，不每次创建新阶段文档。
- 当前局部失败不重新检查所有历史模块；已通过的基线复用hash和版本。
- 小型实现选择由Codex决定并写进acceptance，不反复要求用户确认。改变最终目标、真实硬件操作、共享系统变更不在授权内。
- 外部PX4/资产不可用不停止其他独立任务；新任务数学/物理/信息源仍不正确时不启动学习。
- 先交付可执行增量，再形成研究结论；不能通过增加测试数、文档数或运行规模替代目标方法证据。
