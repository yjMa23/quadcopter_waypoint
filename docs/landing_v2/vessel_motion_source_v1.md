# LANDING_V2_VESSEL_MOTION_SOURCE_V1

本轮使用 MSS 的 Otter 双体 USV 名义 80 kg 工况，平均航速为零，平均艏向沿 ENU 正东。用两个独立 JONSWAP 波列驱动规定运动，以相同的虚拟甲板、初始相对状态和传感时序诊断原 u020、纵向解耦消融和 rules。项目默认继续采用决定 B。 [来源登记](../../benchmarks/landing_v2/vessel_motion_source_v1/source_manifest.json) · [场景登记](../../benchmarks/landing_v2/vessel_motion_source_v1/scenarios.json)

## 来源、坐标与运动

MSS 固定版本为 `e466aea78a264a3c93567c11862441940aeb6b7f`。原始 `otter_80kg.mat` 的 SHA-256 为 `778e7e7a9965c8f6e832fd2aa34b34d862bcf6ccd7d3ab5ca9c748d0a4c7833a`。这是 MIT 许可下公开的 Capytaine 水动力计算数据。目录说明将 55 kg 与 80 kg 标为两个质量工况。固定版 `SIMotter.m` 也引用 80 kg 表，结合 25 kg 名义载荷开展波浪力驱动示例。本轮直接合成 `motionRAO` 的规定运动。 [MSS 数据目录](https://github.com/cybergalactic/MSS/blob/e466aea78a264a3c93567c11862441940aeb6b7f/HYDRO/vessels_capytaine/Capytaine-Vessels.md) · [SIMotter](https://github.com/cybergalactic/MSS/blob/e466aea78a264a3c93567c11862441940aeb6b7f/CRAFT/USV/SIMotter.m)

表格按 surge、sway、heave、roll、pitch、yaw 排列，76 个角频率节点覆盖 0.2–9.5 rad/s，36 个方向为 0° 至 350°，间距 10°。速度维度只有 `U = 0 m/s`。平移响应单位为 m/m，旋转响应为 rad/m，响应相位为 rad。角频率除以 $2\pi$ 得到 Hz。MSS 的相对角表示波浪传播去向，0° 为随浪，180° 为迎浪。ENU 中 0°、45°、90° 的传播角对应 FSD 中 0°、315°、270°。来向与传播去向差 180°。 [来源登记](../../benchmarks/landing_v2/vessel_motion_source_v1/source_manifest.json)

每个波分量都以同一初相驱动六个自由度，响应为 $a_j\operatorname{Re}[H_j e^{i(\omega_j t+\phi_j)}]$。使用 $H=Ae^{i\theta}$，对实部和虚部分别等价地做线性插值，方向网格尾端接回零度列。FSD 至本轮 ENU/FLU 的基变换为 $D=\mathrm{diag}(1,-1,-1)$，平移左乘 $D$，姿态为 $D R_z(\psi)R_y(\theta)R_x(\phi)D$。世界角速度由姿态运动学计算。CG 是水动力运动参考点。时间零点由登记波相定义。源文件复现了数值自由表面相位关系，独立物理波面参考点位置仍待实测标定。 [waveInitialization](https://github.com/cybergalactic/MSS/blob/e466aea78a264a3c93567c11862441940aeb6b7f/LIBRARY/environment/waveInitialization.m) · [waveMotionRAO](https://github.com/cybergalactic/MSS/blob/e466aea78a264a3c93567c11862441940aeb6b7f/LIBRARY/environment/waveMotionRAO.m)

## 甲板、波浪与初态

虚拟接触区为 0.50 × 0.50 m，厚 0.04 m。FLU 中 CG 至顶面中心为 $(0,0,0.30)$ m，至 cuboid COM 为 $(0,0,0.28)$ m，至目标点为 $(0.04,-0.03,0.30)$ m。每个点满足 $p_P=p_O+Rr_{OP}$ 和 $v_P=v_O+\omega\times Rr_{OP}$。甲板底角采样最低 ENU 高度为 0.13885 m，连续区间内距地面碰撞板的保守净空下界为 0.10764 m。静态场景平移为 $(0,0,0)$ m。飞行器、时间、力和惯量维持原尺度。评估物理范围为规定的甲板运动与着陆接触。完整船体碰撞、操纵、尾流、风浪流耦合及飞机对船体的反馈待单独评估。 [场景登记](../../benchmarks/landing_v2/vessel_motion_source_v1/scenarios.json)

目标海况为单方向 JONSWAP，$H_s=0.20$ m，$\omega_p=3.0$ rad/s，$\gamma=3.3$。采用 MSS 中央 99% 能量频带再与 RAO 支持求交。本轮取 100 个等宽区间的中点。实际频带为 2.13463059–9.5 rad/s。目标谱积分为 0.00250604 m²，频带内为 0.00247321 m²，带外为 0.00003283 m²。保留 98.6899% 的目标谱方差。离散方差为 0.00247348 m²，对应离散等效 $H_s=0.19894$ m。波高幅度来自谱的直接离散，保留六轴原幅相，前进平移为零。 [波列 64000](../../benchmarks/landing_v2/vessel_motion_source_v1/inputs/wave_64000.json) · [波列 64001](../../benchmarks/landing_v2/vessel_motion_source_v1/inputs/wave_64001.json)

`wave_seed` 与 `initial_state_seed` 使用独立的 PCG64 随机流。初态按既有半径、方位和净高规则，用 `initial_state_seed + 901` 取样。中性甲板坐标中的根姿态为单位旋转、根相对 twist 为零。运行时将位置和姿态重建到当前场景的顶面坐标。原生 reset 保留零 twist 边界，第一求解区间起按相邻位姿产生运动。初态指纹、预期世界位姿和完整的 36 个顺序槽位均见登记。 [初态模板与场景](../../benchmarks/landing_v2/vessel_motion_source_v1/scenarios.json) · [槽位表](../../benchmarks/landing_v2/vessel_motion_source_v1/slots.csv)

## CPU 数值核验

使用固定源公式的独立标量参考和 SciPy 旋转矩阵。当前环境未执行 MATLAB 或 Octave。单频非零相位、非网格复数插值、周期接缝、非零杆臂及独立五点差分均通过。点速度和角速度的最大差分误差分别为 7.79e-13 m/s 和 1.20e-12 rad/s。足点物理相对速度为 $u_D=R_D^T(v_F-v_C)$，位置误差为 $e_D=R_D^T(p_F-p_C)$，旋转坐标系中的位置导数为 $\dot e_D=u_D-\omega_D\times e_D$。同一配置和种子重建了两份波列和六条 100 Hz 轨迹，并逐字节比对注册数组。 [数值核验](../../benchmarks/landing_v2/vessel_motion_source_v1/numerical_validation.json) · [六自由度与甲板目标点运动图](../../benchmarks/landing_v2/vessel_motion_source_v1/vessel_motion.png)

## 原生资格与冻结策略诊断

正式运行前使用原有 CPU PhysX 运动路径和 `flush_changes` 冷启动规程。每个进程有两次 SDK 启动求解，公开 reset 和 flush 均不增加求解。冷启动探针用 64000 / 62000 / 45°，暖启动探针用 64001 / 62003 / 90°。两者均独立对照已注册轨迹。首次在线检查通过，Kit 退出导致 gzip 尾部未封口，暖启动第 20 个采样缺失。停机后归档原字节，离线验证 39 个完整求解样本。随后将关闭 gzip 提到 Kit 退出前，预登记并使用剩余两次技术机会原样复验。原生 gate 绑定复验的完整归档。 [原始技术停机](../../benchmarks/landing_v2/vessel_motion_source_v1/qualification_export_stop.json) · [资格复验](../../benchmarks/landing_v2/vessel_motion_source_v1/qualification.json)

复验保留两次探针的完整 100 Hz 采样和各自的首两次求解。COM 位姿误差最大为 $1.49\times10^{-8}$，甲板顶面位姿误差最大为 $2.71\times10^{-8}$，区间 twist 分量残差最大为 $4.26\times10^{-7}$，政策观测分量残差最大为 $4.58\times10^{-7}$。原生位姿检查分别使用位置分量误差（m）和等价旋转角（rad），区间 twist 使用 m/s、rad/s。解析瞬时 COM twist 单独记录，与已注册表一致。原生速度由相邻位姿的 10 ms 区间确定。输入仍为 39D 因果观测，稳态数据包延迟为 20 ms，按 reset 数据包启用。冻结 u020 的文件、模型和 RMS 身份与上一轮相同。 [原生核验与容差](../../benchmarks/landing_v2/vessel_motion_source_v1/qualification.json) · [冻结登记](../../benchmarks/landing_v2/vessel_motion_source_v1/manifest.json)

正式 36/36 槽位有效，12/12 三方法组的初态及场景指纹严格配对。所有策略失败均为 10 s 超时。36 个正式槽位没有 fatal 或技术失败。各方法的结果如下，完成时间和载荷中位数仅使用观察到相应事件的回合。 [逐场结果](../../benchmarks/landing_v2/vessel_motion_source_v1/summary.json) · [逐槽账本](../../benchmarks/landing_v2/vessel_motion_source_v1/attempt_ledger.json)

| 方法 | 首触 / 承载合格 / 开始保持 | 完成 / 超时 | 成功完成时间中位数 | 全回合期限余量中位数 | 接触峰值中位数 / 最大值 |
|---|---:|---:|---:|---:|---:|
| 原 u020 | 2 / 2 / 1 | 0 / 12 | — | 0.000 s | 0.685 / 0.745 N |
| 纵向解耦消融 | 12 / 12 / 12 | 7 / 5 | 8.650 s | 0.245 s | 0.761 / 1.215 N |
| rules | 7 / 6 / 6 | 4 / 8 | 8.205 s | 0.000 s | 0.819 / 1.012 N |

期限余量取裁决时剩余时间，微小浮点零在表中写为 0。承载合格采用真值连续承载门槛。载荷是 100 Hz 离散接触峰值。图采用裁决前接触样本峰值，逐场汇总另保留至最后一次公开调用的历史口径。本轮历史峰值均在裁决前或裁决时发生。接触载荷积分为接触样本中力模长乘以 10 ms 后求和。滑移量为接触期间足点相对切向速率的离散路径长度，两者均按样本记录。 [时间、期限和载荷图](../../benchmarks/landing_v2/vessel_motion_source_v1/formal_comparison.png)

| 左方法减右方法 | 仅左完成 / 仅右完成 / 双方完成 | 双方首触的首触时间差中位数 | 双方完成的完成时间差中位数 | 双方接触的峰值差中位数 |
|---|---:|---:|---:|---:|
| 纵向解耦 − 原 u020 | 7 / 0 / 0 | −2.680 s（2 对） | — | +0.095 N（2 对） |
| 原 u020 − rules | 0 / 4 / 0 | +2.695 s（2 对） | — | +0.072 N（2 对） |
| 纵向解耦 − rules | 3 / 0 / 4 | −0.170 s（7 对） | +0.340 s（4 对） | −0.088 N（7 对） |

原 u020 只有两次首触，最早在 8.89 s，单回合最长保持 0.44 s。解耦使负向纵向命令脱离 stage 缩放，所有场景均首触且进入保持，其中 5 个仍在 10 s 截止时未完成。逐场汇总保留首触、承载、接管、卸载、保持和完成事件，包含各阶段耗时、实际保持、甲板有效区域与滑移。原始 trace 和 100 Hz 原生采样保留动作、阶段缩放、约束及实际跟踪。按原 u020、消融、rules 顺序，首触前参考 jerk 投影触发比例的回合中位数为 10.5%、19.0%、13.3%，机体世界速度跟踪 RMS 的回合中位数为 0.0690、0.0774、0.0692 m/s。接触期间的切向路径中位数为 4.3、13.0、10.6 mm。全部槽位均未发生足点在有效区域外落到甲板以下的情况。 [原始工件与复算](../../benchmarks/landing_v2/vessel_motion_source_v1/commands.md)

本轮实际为 40 次尝试、8,646 次公开调用、34,590 次物理采样，对应上限 40 / 10,000 / 42,000。包含 4 次技术探针、3 个进程的 6 次初始化求解和首次截断的原始消耗。正式阶段为 8,626 次公开调用和 34,506 次物理采样。历史累计从 128 / 20,205 / 80,858 更新至 168 / 28,851 / 115,448。 [资格与技术开销](../../benchmarks/landing_v2/vessel_motion_source_v1/qualification.json) · [逐槽账本](../../benchmarks/landing_v2/vessel_motion_source_v1/attempt_ledger.json)

## 证据边界

| 分类 | 状态与证据 |
|---|---|
| `SOURCE_PROVENANCE` | 通过。固定 MSS 版本、80 kg MAT、MIT 许可及来源参考文件均登记并经散列核对。 |
| `SOURCE_NUMERICAL_VALIDATION` | 通过。独立标量复算和解析运动学一致，全部正式波列与轨迹可重建。 |
| `NATIVE_MOTION_QUALIFICATION` | 通过。复验完整归档，两次探针与正式逐样本检查通过，沿用既有容差与因果观测合同。 |
| `SCENARIO_EVIDENCE` | 公开水动力计算场景。波列、安装假设、初态和 12 组配对可追溯。 |
| `DECK_INSTALLATION_GEOMETRY` | 虚拟试验安装。目标船接触区、甲板法向和 CG 杆臂待测。 |
| `FROZEN_POLICY_DIAGNOSTIC` | 通过。36 个有效结果覆盖三个冻结方法和全部三对方法差值。 |
| `FORWARD_SPEED_QUALIFICATION` | 待建立。源表速度维度只有零速。 |
| `TARGET_VESSEL_QUALIFICATION` | 待建立。需要目标船的载荷、运动和几何数据。 |
| `REAL_REPLAY` | 待建立。需要同步实采运动、波面和接触记录。 |
| `PX4_CLOSED_LOOP` | 待建立。本轮控制执行沿用 Isaac CPU 的速度控制仿真模型。 |
| `ENGINEERING_VALUE` | 在未缩放的参考运动下定位了部分首触与期限瓶颈。两份独立波列只支持有限配对诊断，可靠性与算法优势仍待独立证据。 |
| `FINAL_METHOD` | 维持决定 B。原纵向 stage 耦合仍为默认，纵向解耦保留为对照。 |

## 复算

180 项定向检查通过。两次独立复算生成的场景、核验、账本、汇总和两张 PNG 均逐字节相同。定向检查排除两份训练测试模块，既有隔离基线中这两份模块有 9 项失败，涉及本地训练工件和旧 CLI mock。本轮检查覆盖导入、坐标、初始化和回归，本轮没有执行训练、teacher、检查点搜索、阈值调参或自动选择方法。 [基线测试说明](descent_stage_ablation_v1.md) · [复算命令](../../benchmarks/landing_v2/vessel_motion_source_v1/commands.md)


## 下一轮优先 Goal

接入并验收实际 **PX4 SITL 闭环**，沿用本轮已核验的运动输入，验证因果状态、命令接口、执行器响应与触地后的卸载保持。外部需补齐目标船的载荷与 CG、航速和航向、目标甲板接触区与安装变换，以及统一时钟下的六自由度运动、波面参考位置和相位、接触与控制记录。
