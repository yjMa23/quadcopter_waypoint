# RL 辅助 MPC 等待价值分支实验设计（用户已明确授权执行）

## 目的与选定方法

严格执行 2026-12-01 用户方案：一条 MPC/NMPC 降落主线；学习只辅助 COMMIT_CURRENT 与 WAIT_ONE_PERIOD 的时机选择。首批只做成对实验，暂缓训练。直接实现用户选定的同状态因果分支方法；历史策略续训不能识别此问题，离线截取旧飞行后缀也不能提供反事实闭环。

## 版本和已知接口边界

RL 软件复用基准为已 ACCEPTED 且干净的 116 候选 c943e27a8da212225f9f865b89a71d57a5d6361a，job-2afaca00e0c356b931eccb19e59d9ee117797d0c11448a39adc3c699ff571a6e。089 轨迹仍绑定原 b6bb5744b745a8e8c64962e5cc2a7f22a06dc608，不能改写历史方法身份。
MPC 源已读回 e2529c2c7d9b9fd2a5b8a6af8922be8a0a4f2c57；ContactWindowTask::evaluate 会按模型确认自动提交，缺显式 WAIT/COMMIT 外部选择及 Isaac Lab 适配。最小待实现边界为冻结状态 reset/restore、observe_candidate、step(COMMIT|WAIT,0.05s)、同一 terminal_rollout/捕获控制，以及因果预测/噪声接口；先如实完成不依赖该接口的诊断。
MPC 的现有 STATIC 功能通过只代表零计算延迟的离线功能；不能当作动态/50ms 实时或 Isaac Lab 已集成资格。
另有独立的 BLOCKED_MODEL_AND_CONTACT_GEOMETRY_MAPPING：MPC冻结配置为1.5kg合成机体、非零COM偏置、四足及2.4m甲板；089为0.028200002387166023kg Crazyflie、单SIM_MODEL_ONLY接触代理及0.5m甲板。必须在RL侧重新冻结同一Isaac机型的质量/惯量/COM/脚几何/推力与机体率执行器/碰撞模型；不能原样输出1.5kg控制、只缩放推力或继承MPC旧STATIC资格。

## 首批及共同口径

四场景：w64200-i62200-d090、w64200-i62201-d090、w64201-i62200-d090、w64201-i62201-d090。保留成功/超时/fatal。统一首个双合法决策点，不能基于结果挑帧。若缺合法性 oracle 则 legal_action_pair=UNOBSERVABLE_MPC_INTERFACE，不得标成“无等待机会”。
waiting_dt=0.05s；原10s任务截止绝对不动。先查两个系统驻留要求，主指标用较长时长，原阈值旁列。时间以同一089场景 reset epoch 的秒为统一基准。历史089保持25Hz policy/100Hz physics；新COMMIT/WAIT采用20Hz，一次WAIT精确推进5个10ms物理tick并在末端接收届时已到达的观测，禁止用一次旧40ms env.step、两次旧step或改时间标签替代50ms。本轮共同截止固定为t_reset+10.0s，WAIT/分支/恢复不得重置；MPC历史STATIC的1000→1030s只作来源证据，不能继承30s时限。落点材料点速度使用 v_origin + omega × R*r，法向由甲板姿态旋转，不能用甲板中心速度替代。
真值只可复现甲板/独立评价，不进入决策特征。所有真实 branch starts 入分母，恢复/缺失/超时均保留；数据缺失不填0。分支前同态核对包括姿态/速度/控制器隐藏状态/估计器/随机数与外生时间索引。

## 完整交付

1. frozen_sources.json：089/090/116/MPC 版本、输入路径/raw SHA256、各对照身份。
2. trajectory_alignment.json：坐标/时基/落点/法向/局部材料速度与事件重建；缺项与精度阈值原样标注。
3. paired_089.csv、paired_089.json：每回合可恢复性、双合法状态数/原因、A/B各提交/首触/支撑/驻留/截止/失败阶段、类别。未执行A/B填NOT_RUN_MPC_INTERFACE_BLOCKED，统计 denominator=0，不能记0/4失败。
4. representative_timing.svg：可导出的精确数据时序图。若未闭环，显著写“089 historical interface diagnostic; A/B not run”；不得伪造分支曲线。
5. report.md 与最小接口schema/后继指令。若阻塞，保留同一个M1里程碑，下一步只补具体适配器；不要退回旧PPO/SIH路线。

## 验收和风险

独立核原件身份/四回合/统计口径/无真值泄漏/WAIT耗时；不把测试脚本通过等同科学假设通过。原生实验须登记当前完整代码和runner上限，已耗尽旧预算不重置。诊断作业0 physics/0 policy/0 training，无需原生实验准入。阶段交付依用户规则提交并同步远端。
