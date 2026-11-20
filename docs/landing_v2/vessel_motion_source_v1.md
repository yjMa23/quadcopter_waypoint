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

<!-- 待填入原生资格与正式结果 -->

## 证据边界

<!-- 待填入分类验收状态 -->

## 复算

定向检查排除两份训练测试模块，既有隔离基线中这两份模块有 9 项失败，涉及本地训练工件和旧 CLI mock。本轮检查覆盖导入、坐标、初始化和回归，本轮没有执行训练、teacher、检查点搜索、阈值调参或自动选择方法。 [基线测试说明](descent_stage_ablation_v1.md) · [复算命令](../../benchmarks/landing_v2/vessel_motion_source_v1/commands.md)
