# MPC wait-value M1 接口诊断报告

## 结论

本包是 `INTERFACE_DIAGNOSTIC`，不是 MPC A/B 性能实验。四个同状态 COMMIT/WAIT 分支均为 `NOT_RUN_MPC_INTERFACE_BLOCKED`，性能分母为 0，wait-value 假设仍为 `UNTESTED`。当前科学状态同时为 `BLOCKED_MPC_ACTION_AND_PLANT_INTERFACE` 与 `BLOCKED_MODEL_AND_CONTACT_GEOMETRY_MAPPING`。本次没有启动 physics、policy forward、training 或 A/B branch。

## 已完成证据

只读 CLI 从冻结 089 原始 events/samples 独立提取了四个 90° 终止历史：`w64200-i62200-d090`、`w64200-i62201-d090`、`w64201-i62200-d090`、`w64201-i62201-d090`。历史结果为一例成功、三例失败，只用于接口准备度与时序诊断，绝不把历史 UAV 后缀当作反事实分支。代表图固定选择 `w64200-i62200-d090`，图中的触地与裁决标记直接来自该场景终止事件。

样本核验要求每场景两个 reset 记录、solved 时钟严格按 0.01 s 递增，并要求末样本时间等于实际 verdict time。已复用冻结的 12 场景、9812 历史行 archive audit，没有重跑旧物理审计。真实接触使用 truth touch；estimated touch 是延迟观测，两者不互换。CLI 对四个场景逐条从 raw xyzw pose、twist 与 `r_dc/r_bf` 重算 deck top、目标点、proxy 点的坐标和材料点速度，并重算法向单位误差；各场景最大误差完整保存在 `coordinate_alignment.per_scenario_raw_reconstruction`。没有 MPC 状态的跨系统 residual 标记为 `NOT_VALIDATED`，没有虚构零误差。

坐标合同明确区分 Isaac ENU/FLU/wxyz、原始 pose xyzw 与 MPC NED/FRD/wxyz。原始四元数先由 xyzw 重排为 wxyz，再施加固定基变换；世界位置采用 `p_ned=[p_enu_y,p_enu_x,-p_enu_z]`，机体系向量采用 `v_frd=[v_flu_x,-v_flu_y,-v_flu_z]`。甲板偏移为 `p_target=p_deck_top+R_deck*r_dc`，法向为 `R_deck*[0,0,1]`，材料点速度为 `v_origin+omega×(R*r)`。这些数值只验证 Isaac 档案内部恒等式，跨 MPC 仍为 `NOT_VALIDATED`。

首脚法向速度和切向速度全部保持 null。档案只有飞行器中心或单一 proxy，缺少独立脚身份及脚材料点速度；`w64201-i62201-d090` 的 fatal 零字段是未观测占位符，不能当作零冲击速度。

## 固定实验合同

WAIT 是 0.05 s，精确等于 5 个 0.01 s physics tick；旧 25 Hz / 0.04 s policy 周期只作历史说明。两支必须共享 089 reset epoch，绝对截止为 reset+10.0 s，不继承 MPC STATIC 1000→1030 的 30 s 预算。共同主驻留口径为 1.0 s，同时分别保留 MPC 0.1 s 与 Isaac support 0.12 s、unload 0.4 s、zero-output hold 1.0 s。候选仍由冻结模型规则选择，合法性、安全等待、恢复和中止归模型所有，预测器不得读取未来真值。

## 缺失接口与下一步

下一适配器必须以最小可调用接口提供：`observe_candidate()` 无提交观察；`step(COMMIT_CURRENT|WAIT_ONE_PERIOD)` 并让 WAIT 精确推进 0.05 s；从同一 reset/seed 做确定性 prefix replay（当前没有任意 hidden-state restore）；按绝对时间共享外生运动、噪声和因果预报；`terminal_rollout()` 运行同一真实 MPC/NMPC 与 plant 闭环到固定截止；独立首脚接触身份及材料点速度观察器。

在闭环前还必须冻结共同 Isaac 专用模型映射。现有 MPC 是 1.5 kg、惯量 `[0.025,0.03,0.045]`、非零 COM、四脚和 2.4 m 甲板；Isaac 档案是 0.028200002387166023 kg、不同惯量、单 proxy 与 0.5 m 甲板。质量、惯量、COM、执行器、碰撞、四脚/代理和甲板几何未映射前，不得跨模型报告任何物理性能。
