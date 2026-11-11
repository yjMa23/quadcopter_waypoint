# Target-driven Hierarchical Landing v2 — 本轮验收

2026-11-11。原地分支 `refactor/target-driven-hierarchical-landing-v2`，起点 `ab8505b`。本轮实现与有限实验已收口，**最终自主着陆方法尚未完成；学习 pilot 也不能称预算合规、方法成功**。

最重要的执行缺陷：教师采集保留256回合后，部分满额行仍继续执行规则动作。时序审计证明实际至少257个完整尝试，精确总数无法恢复。原始数据/日志未改写；43584个教师仿真 transitions 可精确核算。采集器已改为单回合 cohort，并用公开动作让先完成行保持高度；没有追加采集。**teacher-budget=FAIL，BC及BC-init均只作探索性结果。** [审计](../../benchmarks/landing_v2/20261111/teacher_budget_audit.json)。

| 项目 | 当前结果 | 证据/限制 |
| --- | --- | --- |
| architecture | IMPLEMENTED | Env/Cfg直接继承DirectRLEnv/DirectRLEnvCfg；组件组合；实际新任务进程无旧Env导入 |
| CPU physics/reset | PASS | 1/16-env各十轮full/乱序subset reset、256普通step、自动reset；未选行/未来场景游标隔离，无额外全局solve |
| state-source | 因果合同通过，质量有限 | sensor_emulated：20ms延迟、零注入噪声、可测pose/twist/IMU/已知推力；真值仅评价；误报/漏检/检测时差保留。视觉实测未接入 |
| control-feasibility | CPU surrogate +消息合同 | Route A，完整世界参考限幅/滤波，最终加速度推导推力方向；有限加速度余量改善法向姿态；真实PX4闭环未验证 |
| baseline | 移动/旋转实际可执行成功及失败 | moving19/32、rotating20/32、combined22/32；假接触引起的早卸载判失败 |
| learned-policy | FAIL | scratch与BC-init各seed42/43、每run500updates；最终各新profile均0/32。BC有少量闭环成功但teacher预算失败，固定stage更好 |
| PX4-SITL | NOT_RUN | ROS Humble/rclpy可见；无已识别本地PX4、px4_msgs、XRCE Agent或SITL进程/镜像。未连接硬件、未解锁 |
| GPU | 分项记录 | CPU物理+CUDA learner真实1次更新通过；GPU渲染视频通过；新版GPU物理NOT_QUALIFIED，旧GPU smoke仅兼容PASS |
| legacy-assets | 已保留，外部缺件4项 | 旧tag/benchmark/唯一资产未删除；旧主机已授权connector两次返回-32603；全历史4失败如实保留 |

## 数学、信息与执行合同

动作前三维是 `u_D=R_Dᵀ(v_f-v_c)` 的归一化接口，第四维连续承诺s；不是旋转坐标位置导数、wrench、姿态或候选选择器。c是甲板固定目标，f是无人机固定foot proxy，b在本模型中明确是root-link actor origin。W=ENU、B=FLU、D原点为甲板top centre，内部wxyz。目标偏心和foot偏置分别补偿两侧omega×r；实际世界body-point参考再受速度/加速度/jerk限制。

39D观测由字段表生成：[schema及hash](../../configs/landing_v2/obs_schema_v2.json)。actor/critic共用部署类别输入，含数据年龄、有效位和10s内在期限剩余时间。无物理contact force、未来轨迹或特权critic。`ideal_state`另标oracle-state；当前正式评价均sensor_emulated。真实ArUco/飞控映射还需要相机外参、时间同步、坐标/参考点标定和实际机体/推力模型；未伪造完成。

估计Supervisor负责接管，独立TruthSnapshot/Evaluator负责真实支持、已执行卸载及零输出保持。连续支持0.12s、卸载0.40s、保持1.00s和原阈值集中于[evaluator.yaml](../../configs/landing_v2/evaluator.yaml)，10s期限未延长。所有正式控制均经env.step(action)，runner不写机器人pose/twist或私有姿态参考。PPO使用原rl_games优化；接管后动作在物理和奖励中无效，实际三种日志模式/动作干预轨迹及回报逐元素一致。

Route A的姿态来自同一最终specific force，未重新使用独立SLERP。纯函数拒绝hover加任意30°精确倾角的冲突请求，小倾角在0.35m/s²余量内改善。飞控接口只有velocity/accelerationFF/yaw；CPU内部wrench是surrogate执行/卸载，不冒充PX4速度消息或实机停转。heading固定ENU east，yaw运动不要求船艏对齐。`saturation_fraction`统计参考受到滤波/投影修改的比例，**不是电机达到硬限幅的比例**。

本机仿真模型实读质量0.0282000024kg、COM相对root link偏置全零，惯量见[model_description](../../benchmarks/landing_v2/20261111/model_description.json)。foot的-0.035m和评价中的penetration均为proxy定义，不当作真实碰撞网格穿透或用户实机参数。Isaac的legacy root_pos与root_lin_vel分别属于link和COM；新后端使用一致的root_link pose/twist。零COM偏置证明此边界修复不改变已保存的本机正式轨迹。

## 正式闭环结果

同一控制器、监督器、评价器、场景seed2000–2031，每profile32回合，按env配额收集。最终源码的时间戳/authority修复后复核；CPU torch线程1，与learner一致。所有失败均保留，不只收先完成的成功行。

| 公开策略 | approach_static | moving_warm | rotating_warm | combined_warm |
| --- | ---: | ---: | ---: | ---: |
| rules | 27/32 | 19/32 | 20/32 | 22/32 |
| fixed-stage rules | 25/32 | 24/32 | 18/32 | 20/32 |
| BC learned-stage（探索性） | 9/32 | 8/32 | 5/32 | 5/32 |
| 相同BC xyz，stage固定+1 | 22/32 | 22/32 | 21/32 | 16/32 |
| scratch PPO seed42 | 0/32 | 0/32 | 0/32 | 0/32 |
| scratch PPO seed43 | 0/32 | 0/32 | 0/32 | 0/32 |
| BC-init PPO seed42 | 0/32 | 0/32 | 0/32 | 0/32 |
| BC-init PPO seed43 | 0/32 | 0/32 | 0/32 | 0/32 |

四个PPO的fixed-stage动作消融也均0/32。固定stage只改公开动作第4维，xyz逐元素不变。共12种策略变体×4profiles×32=1536回合；[完整汇总](../../benchmarks/landing_v2/20261111/formal_summary.json)、[逐回合压缩记录](../../benchmarks/landing_v2/20261111/formal_episodes.json.gz)、[阶段/接管前后回报与饱和指标](../../benchmarks/landing_v2/20261111/phase_metrics.json)、[图](../../benchmarks/landing_v2/20261111/formal_comparison.png)。完整reset前observation、CSV、manifest在`outputs/landing_v2/comparison_release/`。

旋转场景中，BC平均每回合有35.06次承诺降低事件，实际接管样本约4.31%，接管前/后平均回报-3.04/+5.16；BC固定stage为21/32，优于其learned-stage的5/32。scratch42和BC-init42旋转场景接管比例均0、接管后回报0，失败来自接近/下降阶段；其参考修改比例1.0。成功不能解释为隐藏脚本独自替PPO完成。两seed和带实现缺陷的历史pilot不足以作算法优劣统计结论。

旧easy开发回放static/translation/heave×145/146/147为3/3、3/3、2/3，保留heave早接管失败。[实际回放/回报检查](../../benchmarks/landing_v2/20261111/easy_release.json)。成功约79.11、等待-2.23、明确fatal约-47.81；奖励完整公式训练前冻结于[reward.yaml](../../configs/landing_v2/reward.yaml)，没有训练中改权重或放宽标准。

## 数据、学习预算与实现缺陷

- 教师保留moving96、rotating96、combined64，共256回合、163个原评价成功；真实完整尝试至少257，故预算FAIL。原数据`outputs/landing_v2/teacher/teacher.pt`保留，原始summary与修正audit分开。
- BC30epochs，用15763个训练/4930个按episode/场景拆分的成功飞行样本；按held-out MSE选模。没有把离线MSE称为闭环能力。
- scratch/BC-init各seed42/43，每run500updates、N16/H24/minibatch384，共**768000唯一PPO优化transitions**。scratch42含CUDA上的首384和CPU上的191616，另三run各192000；失败launcher消耗0。未追加训练、未丢seed。
- 每100updates对四类场景各32验证，历史共2560验证回合、579376个仿真transitions，单列为评价成本；正式复核另计于[evaluation_cost](../../benchmarks/landing_v2/20261111/evaluation_cost.json)。教师/验证成本没有藏进或冒充PPO训练计数。[预算账](../../benchmarks/landing_v2/20261111/learning_budget.json)。
- 静止课程仅首100/500updates=20%，随后moving、rotating和combined；训练场景1000–1127，验证2000–2031，3000–3063未接触。

四个pilot进程加载的是修复前监督/评价/训练主体实现（`941963d`可追溯）。后来修复：支持失去后不能沿用历史确认、第一卸载interval不能漏掉失接触、验证不能重置训练RNG、最后子步authority one-hot必须立即更新、延迟年龄需float64绝对时间计算。原教师BC mask可能含接管后的一条动作，历史RNG/时间戳和评价缺陷均限制学习结论。**预算耗尽后没有重训/重采；当前源码修复由行为测试、真实runtime、真实Agent restore及无更新闭环评价验证，不能称修复后学习已通过。** [学习曲线](../../benchmarks/landing_v2/20261111/learning_curves.png)、[每100次更新验证](../../benchmarks/landing_v2/20261111/periodic_validation.json)。

## checkpoint、恢复与复现

[checkpoint清单/hash](../../benchmarks/landing_v2/20261111/checkpoints.json)列出真实BC和四个final PPO文件，均保存在ignored outputs，未生成任何缺失历史checkpoint的替代品。保存model/RMS/optimizer/epoch/frame/RNG/scheduler与配置合同；维数由schema生成，错误obs/action/control版本拒绝。CPU固定输入推理逐元素一致；CUDA首更新迁到CPU误差1.8626e-7，提前声明容差1e-5。

真实Agent无更新恢复：[restore_only](../../benchmarks/landing_v2/20261111/restore_only.json)，model/optimizer精确一致、epoch500/frame192000，新增transitions0。恢复不包括整个PhysX/传感器/参考记忆的位级连续轨迹，重新开始仿真episode。内在期限terminated/bootstrap0；外部采样截断使用reset前terminal-next observation，项目wrapper修正stock V(current)近似，不重写PPO。

[实际命令](../../benchmarks/landing_v2/20261111/commands.sh)、[正式验收argv](../../benchmarks/landing_v2/20261111/release_commands.json)、[视频argv](../../benchmarks/landing_v2/20261111/video_commands.json)。历史训练重放须保留其实现版本并复用原始数据/初始checkpoint；当前修复后的源码不是历史训练的位级重放声明。当前预算已经结束，不自动执行新采集或重训。

## 实际视频和轨迹

以下均CPU物理、sensor_emulated、无oracle动作注入，25fps H264、1280×720；全部ffprobe及全解码通过；已查看旋转rules触地/终端、BC终端和PPO失败终端关键帧，未声称人工完整观看全部视频。渲染GPU不代表GPU dynamics。

- [旋转rules成功 seed2005，4.88s](../../outputs/landing_v2/video_rules_rotating_2005/rotating_warm/rollout.mp4)，[轨迹](../../outputs/landing_v2/video_rules_rotating_2005/rotating_warm/trace.jsonl.gz)。
- [旋转BC成功 seed2006，6.28s；探索性](../../outputs/landing_v2/video_bc_rotating_2006/rotating_warm/rollout.mp4)，[轨迹](../../outputs/landing_v2/video_bc_rotating_2006/rotating_warm/trace.jsonl.gz)。
- [旋转scratch42失败 seed2009，4.44s](../../outputs/landing_v2/video_scratch_42_rotating_2009/rotating_warm/rollout.mp4)，[轨迹](../../outputs/landing_v2/video_scratch_42_rotating_2009/rotating_warm/trace.jsonl.gz)。fatal时已飞出固定相机画面，失败未删除。
- [静止rules完整卸载保持 seed145，3.44s](../../outputs/landing_v2/video_rules_static145/static_easy/rollout.mp4)，[轨迹](../../outputs/landing_v2/video_rules_static145/static_easy/trace.jsonl.gz)。

## 复核、遗留资产与边界

最终新版unit **46 passed**；真实新任务1/16 runtime、last-substep takeover、部分reset未来游标、日志模式/无效动作不干预、实际wrapper、CPU checkpoint恢复通过。全历史pytest仅完整执行一次，修复前快照为312 passed、21 subtests passed、4 failed；后续审查修复只跑新版定向范围，未反复重跑历史矩阵。四个失败均为`test_actor_preserving_checkpoint_migration.py`中缺资产，完整日志/XML保留于benchmarks。

旧CPU1/16 reset与旧16-env GPU smoke各执行一次PASS。新任务训练/运行不导入历史Env；旧结构锁定测试保留在legacy/full-suite范围，不进入`tests/landing_v2`主线job。旧GPU候选复用原hash且仍NOT_QUALIFIED，未升级/追逐GPU接口。

独立全分支审查一次，Important问题均修复并有RED/GREEN，未请求第二轮；[审查记录](../../benchmarks/landing_v2/20261111/review.md)。原纯真值测试的无关dictionary不足以覆盖Env接线，已补真实SDK边界回归：[state_boundary](../../benchmarks/landing_v2/20261111/state_boundary.json)。仅改变接触真值缓存和未执行的未来运动参数，真实评价改变而实际SensorPacket/编码/动作/估计接管不变；零物理步，缓存/原生状态完全还原，不制造策略成功。当前审查意见无延后项。

四个缺失原件仍为`logs/imitation/behavior_cloning/{bc_init_rlgames.pth,best_bc.pth}`、`logs/imitation/expert_dataset/manifest.json`、`logs/imitation/actor_preserving_ppo/bc_init_separate_formal_lambda50.pth`；预期hash沿用`benchmarks/native_reset_fix_20261110/original_assets.sha256`。未猜地址、开放远端服务或改写旧结果。

本轮不合并、不推送，不操作真实硬件、不升级共享Isaac环境。真实视觉标定、PX4闭环/终端接管、可靠移动旋转学得策略和完整消融统计仍未完成。
