# 5090 reproduction and physics-rate deck contact — 2026-11-09

后续记录：[2026-11-10 真实任务接入与独立验收状态](physics_rate_task_integration_acceptance.md)。本文件保留上一轮实验结论。

**结论：旧环境复现通过；CPU 因果参考通过；5090 GPU 修复验收受阻，未完成。**

研究定位以 [最终研究目标](RL_PROJECT_FINAL_RESEARCH_TARGET.md) 为准。
本轮从干净的 `3b0d3d6` 新建 `fix/physics-rate-deck-contact`。
未修改生产环境、历史 benchmark、checkpoint、reward、控制器、材质、接触或成功阈值。
未训练 PPO，未进入 S7 retry、S8、SITL。此结果不能作为新的着陆成功率。

## 环境与迁移结论

复用已有 Python：
`/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python`。
仅设置本进程 `PYTHONPATH=/home/wlsea1/quadcopter_waypoint/source/quadcopter_waypoint`，
未安装、升级或修改其他项目依赖。

| 项目 | 实际值 |
| --- | --- |
| GPU / driver | RTX 5090 D v2，24455 MiB；580.178.04；compute capability 12.0 |
| Python | 3.11.15 |
| Torch / CUDA runtime | 2.11.0+cu128 / 12.8 |
| Isaac Sim | 5.1.0.0，位于上述 venv 的 site-packages/isaacsim |
| Isaac Lab | `/home/wlsea1/aa-workspace/IsaacLab`；VERSION=2.3.2；distribution metadata=0.54.2 |
| Isaac Lab HEAD | `37ddf626871758333d6ed89cf64ad702aef127d0`，工作区干净 |
| physics tensors | omni.physics.tensors 107.3.26+107.3.3 |
| Python tests | 最终可运行集合 207 passed，21 subtests passed；6 个 actor-preserving 文件因缺少 rl_games 无法收集 |
| checkpoint | 本轮所有检查均不依赖 checkpoint；没有加载或生成 checkpoint |

原环境使用 `/home/j/anaconda3/envs/env_isaaclab`；本机 shell 默认也没有 `python`。
这些路径/依赖差异与接触问题分别记录。未为补齐无关训练测试而改动共享环境。
初始针对性检查为 51 passed；旧 1-env、16-env GPU smoke 均为 PASS。
完整环境信息、原始日志、复现命令见
[证据目录](../benchmarks/physics_rate_deck_contact_20261109/commands.txt) 和
[环境清单](../benchmarks/physics_rate_deck_contact_20261109/environment.json)。

## 已安装 API 的实际行为

`RigidObject.write_root_pose_to_sim` → `write_root_link_pose_to_sim`：先写 Lab 缓存，
将 wxyz 转为 xyzw，然后调用 `root_physx_view.set_transforms`。
这是绝对变换写入，不能由调用名称推断为 solver kinematic target。

同版本 `RigidBodyView.set_kinematic_targets` 接受 **完整 view 大小**的 `(count, 7)`
xyz/xyzw 缓冲及唯一环境索引；目标使用世界坐标（本场景 subspace root 为 `/`）。
CPU 后端实测可用；GPU 后端实测抛异常，同时记录：

```text
GPU Rigid Body View kinematic target setting not implemented.
Exception: Failed to set rigid body kinematic targets in backend
```

原始源码片段保存在证据目录的 `installed_*_api.txt`。
[Omni Physics 107.3 API](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physics.tensors/docs/api/python.html)
给出了接口契约；本轮 GPU 能力判定以实际异常和运动数据为准。
[PhysX kinematic actor 说明](https://nvidia-omniverse.github.io/PhysX/physx/5.8.0/docs/RigidBodyDynamics.html#kinematic-actors)
解释了 target 与直接 global pose 写入对接触驱动的区别；该 SDK 文档不是本机 GPU 接口可用性的证明。

GPU USD transform 候选也做了有界检查：默认 Fabric、关闭 Fabric、关闭 Fabric 后
`flush_changes + render`。测试中的甲板都未执行预定运动。
其“100% 接触”是甲板不动造成的假阳性，明确拒绝。
这只排除了本轮测试的通道，不声称所有可能的原生扩展方案都不可行。

## 最小刚体 A/B 对照

入口：`scripts/rl_games/probe_physics_rate_deck_contact.py`。
生产 deck cfg 原样复制，几何 0.5×0.5×0.04 m、材质、碰撞 offset、solver 参数不变。
动态 box 为 0.032 kg、0.06×0.06×0.04 m；同一后端内 A/B 的全部设置一致。
dt=0.01 s，policy decimation=4；每 case 100 个静止 warmup step 后运动 300 step。
主统计窗口为运动第 21–300 步，共 2.8 s；warmup 和瞬态也完整保留。

| 模式 | 时间与写入 |
| --- | --- |
| A / `policy_rate_absolute_v0` | 每四步将同一解析轨迹的 policy 区间终点绝对 pose/twist 写入，然后保持四个 physics step |
| B / `physics_rate_kinematic_v1`（候选标签） | 每步提交同一轨迹的下一步终点 target，由 solver 生成区间速度；不运行时覆写 twist |

上述标签仅用于诊断数据，**没有新增生产配置模式**。
每次 case 初始化用 absolute state 重置，再对 CPU target 路径初始化同位 target。
数据记录目标时间、policy phase、解析/目标/实际 pose、解析/实际 twist、位姿差分速度、
box 状态、过滤接触力及接触位。实际状态直接取自 PhysX view，避免将 Lab 写入缓存误当实际运动。
trace pose 使用 xyz/wxyz，twist 使用世界系 m/s 和 rad/s；target API 边界显式转换为 xyzw。
每次 `scene.update(0.01)` 刷新后读取传感器。

场景：静止；0.15 m/s 平移；0.08 m、0.5 Hz 升沉；roll/pitch 幅值 0.03/0.02 rad
的小幅旋转；混合运动；静止甲板上给 box 一次 1 m/s 向上速度的真实分离。
分离观察窗口为脉冲后第 4–11 步，要求力接触消失且中心 clearance > 1 cm。
`center_clearance_m` 是 box 中心相对甲板平面的 proxy，不是实际 collider penetration。

CPU 1-env 结果（16-env 同样全部通过 B 的完整矩阵）：

| 场景 | A 接触占比 | A 接触丢失次数 | B 接触占比 | B 丢失次数 |
| --- | ---: | ---: | ---: | ---: |
| 静止 | 100% | 0 | 100% | 0 |
| 平移 | 55.36% | 2 | 100% | 0 |
| 升沉 | 71.79% | 36 | 100% | 0 |
| 小幅旋转 | 100% | 0 | 100% | 0 |
| 混合 | 37.86% | 25 | 100% | 0 |
| 主动分离 | 93.21% | 1 | 93.21% | 1 |

CPU B 的最大位置误差为 0（当前 float32 精度下），最大姿态误差约 1.88e-9 rad，
角速度与实际姿态差分的最大误差约 9.41e-8 rad/s。连续支持接触均达完整 2.8 s。
CPU A 写 kinematic velocity 被底层拒绝并报 `Body must be non-kinematic`；
GPU A 则能报告非零 root velocity，但实际甲板仍保持四步。
因此只做各后端内部 A/B 比较，不将 CPU/GPU A 的 twist 数值当作等价实验。

GPU 16-env USD 候选虽然接触连续，却有最大 0.45 m 平移误差、0.08 m 升沉误差、
0.035918 rad 姿态误差。由独立运动 gate 拒绝，不能作为 GPU B 修复。

![实际运动、速度与接触力对照](../benchmarks/physics_rate_deck_contact_20261109/heave_comparison.png)

测量 gate 使用位置 1e-5 m、姿态 1e-4 rad、速度 1e-4 m/s、角速度 2e-4 rad/s
的误差上界，并要求支持场景接触全程保持、分离场景确实离开。
这些是新 probe 的测量验收限，不改变生产接触阈值 0.02 N 或成功标准。
测试覆盖缺场景/环境、静止甲板假阳性、姿态/twist 不一致、分离未检测，
也会重新检查保存的 CPU/GPU 实验摘要。

## 原无人机诊断与剩余问题

5090 上原封不动运行 contact-retention diagnosis，seed=145：

- 首次接触 `144/3`，XY=0.03461919 m，相对角速度=2.0444076 rad/s；U4 reproduction=true。
- held angular-rate oracle 后 safe_contact=true，但下一 policy boundary 的 `145/0` 丢失接触。
- 甲板绝对位姿跳变 5.908 mm、0.0006905 rad；最长 physics contact 0.02 s；最大 settle count=1。
- 与历史 V2 一致，说明迁移没有制造一个新的接触丢失现象。

oracle 仍为 **DIAGNOSTIC ORACLE ONLY / NON-DEPLOYABLE**。
修正后的 GPU 无人机对照没有运行，因为没有通过运动 gate 的 GPU B。
不能报告接触连续性“已经改善”，也不能从 CPU box 参考推导无人机正式成功率。
原有角速度 authority、rebound 与终端控制问题尚未被修复，S7 仍 FAIL。

## 交付、未完成项与停止

完整 CSV 使用 gzip 保存；`comparison.csv` 为逐 case/逐 env 指标。
所有检查命令与原始输出保存在新的证据目录，初始全量测试错误和早期探针输出还保留在
`logs/physics_rate_deck_contact_20261109`。初版独立 probe 在退出时未清理 context，
曾在数据写完后超时；最终版清理 callbacks/instance 后正常退出。
Kit shutdown 还会使已抛 GPU 异常的进程返回 0，因此必须检查 `runtime_error.json` 和
`summary.qualification`，不能将进程退出码作为成功证据。

[22.84 秒旧语义 GPU smoke 视频](../benchmarks/physics_rate_deck_contact_20261109/smoke_1env.mp4)
用于检查环境复现，不是修复演示；已检查编码/尺寸/时长并查看 12 s 抽帧，未代替人工完整审阅。

本轮证据支持“solver-consistent 目标有助于接触保持”，推翻了
“安装版本 GPU tensor target 可直接使用”和“USD 候选只要连续接触即可判定有效”两个假设。
**具体阻塞是本机 GPU 后端没有通过验证的运动学目标驱动通道。**
遵守不盲目升级、不复制整套环境的边界，本轮不提交未经验证的生产修复。
版本化生产模式、生产部分环境 reset/index/cache 回归、修正后 GPU 1/16-env 和无人机回归
均标记为 **BLOCKED / 未完成**，不能将本轮标为 moving-deck contact gate PASS。
工作保留在请求的分支，未提交“修复”commit，未合并或推送；停止于此，不自动追加训练或诊断。
