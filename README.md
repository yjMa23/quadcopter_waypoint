# Quadcopter Waypoint RL

基于 Isaac Lab External Project 的四旋翼运动甲板自主降落项目。当前研究定位以 [最终研究目标](docs/RL_PROJECT_FINAL_RESEARCH_TARGET.md) 为准：RL 学习三维甲板相对接触点速度与连续阶段，解析层协调可执行参考，面向视觉估计与真实 PX4 低层。历史 RL 任务与 benchmark 保留原语义。

当前主线：[Target-driven Hierarchical Landing v2](docs/landing_v2/README.md)。新任务直接继承SDK基类，39D因果估计观测，统一公开step；移动/旋转规则基线实际成功。四个有界PPO结果仍失败，教师预算审计FAIL，PX4 SITL未运行；[分项验收、checkpoint、实际命令和成功/失败视频](docs/landing_v2/acceptance.md)。不宣称最终方法完成。

2026-11-10 历史可回退入口：[CPU Reference Landing Loop v1 验收](docs/cpu_reference_loop_acceptance.md)。新任务 `Isaac-Quadcopter-ShipLanding-Px4ReferenceLoop-Direct-v1` 使用42维公开观测、`env.step(action)` 和物理时间支持→卸载→保持流程。规则基线9个easy用例与三种16-env批量各32回合通过；PPO仅验证5+2次更新/保存/加载/恢复，**不表示策略已学会着陆**。完整命令、逐回合结果和成功/失败视频见验收文档。新版仅验收CPU，旧22维checkpoint/RMS不兼容，新GPU接触路径未资格化。

```bash
ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab \
PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint" PYTHONNOUSERSITE=1 \
/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python \
  scripts/rl_games/run_reference_landing.py --headless --device cpu --profile static_easy \
  --policy baseline --num_envs 1 --episodes 1 --seed 145 --output-dir logs/reference_landing_new_run
```

上一轮记录：[原生 reset 修复与完整时域验证](docs/native_reset_resolution.md)。**CPU 原生 twist 遗留已修复**：1/16-env 各 10 轮完整/部分重置、256 个策略步及自动重置通过。关闭 oracle 的完整诊断轨迹在 145/146/147 三个种子均达到原 settle 判据；额外观察 1 秒时，145/146 保持，147 未保持，不能声称全面稳定着陆。GPU 修正路径仍未通过资格化；全量测试仍有 4 个历史资产缺失失败。该轮未启动 PPO、S7 retry、S8 或 SITL。

历史过程：[真实任务接入与旧/新对照](docs/physics_rate_task_integration_acceptance.md) 中的 reset BLOCKED 已由上述修复取代，原始证据保留。

上一轮记录：[5090 环境复现与 CPU contact reference](docs/physics_rate_deck_contact_acceptance.md)。

## 历史实现与保留资产

任务 ID：

```text
Isaac-Quadcopter-ShipLanding-PhysicalDeckAttitude-Direct-v0
```

策略接口：

```text
state observation: 22
continuous action: 4
actor: 22 -> 64 -> 64 -> 4, ELU
```

当前策略是 state-based policy，输入包含无人机与甲板的相对状态，不包含相机图像或真实视觉投影。

同时已实现并完成多轮小规模 evidence gate 的独立 PX4-compatible hierarchical 方法。当前 3D-action 版本因 D1 sanity 仍未形成 settled landing，已冻结为 **Fixed-Stage baseline**：

```text
Task ID: Isaac-Quadcopter-ShipLanding-Px4Hierarchical-Direct-v0
22-D observation
→ 3-D normalized deck-relative velocity action [v_t1_rel, v_t2_rel, v_n_rel]
→ PX4-compatible Reference Adapter
→ 25 Hz world/ENU velocity reference
→ 100 Hz VectorizedPx4LikeController
→ thrust + moment
→ Isaac Lab dynamics
```

其 deployment contract 对应 velocity-level PX4 reference；训练 backend 不依赖 ROS2/PX4，且 `VectorizedPx4LikeController != real PX4`。D1 ep30 固定评估虽然达到 `align=48.44% / crash=1.56% / deck miss=0% / ground crash=0% / hard contact=0%`，但 `settled=0% / timeout=98.44% / controller tracking mean=0.4425 m/s`，并存在 high-variation reference 与 post-latch drift，因此不再继续通过 hard `align_success/can_land` 阈值 patch 构造主方法。

历史路线曾将毕业论文第一创新点设为以下内容；该历史实现由 v2 重新建立主线，旧结果仍按原语义解释：

```text
3-D deck-relative velocity
+
continuous learned landing stage s∈[0,1]
+
contact-point rigid-body compensation
+
terminal deck-attitude guidance
+
PX4 low-level reuse
```

RL 只学习 3D relative motion 与 continuous landing commitment；姿态不由 RL 直接输出。Terminal attitude guidance 根据 `stage + deck-surface clearance` 连续从 normal velocity-control attitude 过渡到可行的 deck-normal/deck-heading alignment；PX4 继续承担低层 stabilization。长期设计和 S1 Theory Gate 分别见 `docs/first_innovation_hierarchical_landing_plan.md`、`docs/continuous_stage_terminal_attitude_theory.md`。旧 Fixed-Stage M2 理论和 D0/D1 benchmark 均保留，不重解释旧 checkpoint。

actor-preserving PPO 使用独立 actor/critic：前 10 个 epoch 只更新 critic，之后联合训练；observation RMS 全程冻结，BC actor 通过 `bc_anchor_coefficient=50` 约束。训练 seed 为 42/43/44，validation seed 为 145/146/147，最终 test seed 为 245/246/247。

冻结 teacher：

```text
logs/rl_games/quadcopter_ship_landing_physical_deck_attitude/
expanded_from_physical_deck_ep990_16to22.pth
```

SHA-256：

```text
95424bb0d6b98d8dfbf2455d6fd84e99a77d52bca28489654036a25aea5a697d
```

## 当前结果

独立 test 使用 3 个评估 seed，每个 checkpoint 每个 seed 256 episodes。actor-preserving PPO 的三个 validation-selected checkpoint 共评估 2304 episodes。

| 方法 | settled landing | deck miss | hard contact | ground crash | timeout |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen PPO teacher | 94.66% | 5.34% | 0.13% | 0.00% | 0.00% |
| BC epoch 0 | 86.20% | 13.80% | 0.00% | 0.00% | 0.00% |
| ordinary BC+PPO | 76.69% | 23.05% | 0.91% | 0.00% | 0.00% |
| checkpoint-selected BC+PPO | 91.67% | 8.33% | 0.30% | 0.00% | 0.00% |
| **actor-preserving PPO** | **96.74%** | **3.17%** | **0.09%** | **0.00%** | **0.04%** |

actor-preserving PPO 获得 2229/2304 次 settled landing，Wilson 95% CI 为 95.94%–97.40%。critic-only warm-up 结束时，三个训练 seed 的 actor 参数、确定性动作和 observation RMS 漂移均为 0。hard contact 相比 BC 从 0 增至 0.09%，因此不能声称所有安全指标都严格改善。

完整结果与复现实验包：

```text
benchmarks/actor_preserving_ppo/
docs/actor_preserving_ppo.md
```

## 使用方式

本机环境与 VS Code 导入配置见 [Python 环境与导入问题排查规范](docs/python_environment.md)。
当前机器复用已验证的 Isaac Sim 5.1 / Isaac Lab 2.3.2 环境；以下命令中的环境路径只适用于本机。

激活环境并安装本项目（该 uv 环境没有 pip 模块，使用 `uv pip`；不升级已有依赖）：

```bash
cd /home/wlsea1/quadcopter_waypoint
source /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps --no-build-isolation -e source/quadcopter_waypoint
```

运行测试：

```bash
python -m pytest -q tests
```

图形终端播放冻结 teacher：

```bash
python scripts/rl_games/play.py \
  --task=Isaac-Quadcopter-ShipLanding-PhysicalDeckAttitude-Direct-v0 \
  --num_envs=1 \
  --checkpoint=logs/rl_games/quadcopter_ship_landing_physical_deck_attitude/expanded_from_physical_deck_ep990_16to22.pth
```

该播放命令应在已登录 Ubuntu 桌面的图形终端中执行，不要添加 `--headless`。SSH、tmux、Docker 和离屏渲染说明见 `docs/runtime_display_troubleshooting.md`。

训练与评估入口：

```bash
python scripts/rl_games/train.py \
  --task=Isaac-Quadcopter-ShipLanding-PhysicalDeckAttitude-Direct-v0 \
  --num_envs=256 --seed=42 --headless --max_iterations=200

python scripts/rl_games/eval_metrics.py \
  --task=Isaac-Quadcopter-ShipLanding-PhysicalDeckAttitude-Direct-v0 \
  --checkpoint=<CHECKPOINT> \
  --num_envs=64 --episodes=256 --seed=245 \
  --csv=<OUTPUT.csv> --headless
```

可直接复现的完整命令分别位于：

```text
benchmarks/imitation_hybrid/commands.txt
benchmarks/checkpoint_selection/commands.txt
benchmarks/actor_preserving_ppo/commands.txt
```

## 文档与资产

| 内容 | 入口 |
| --- | --- |
| 理论文档索引 | `docs/README.md` |
| 升沉甲板精确降落 | `docs/heave_precision_theory.md` |
| 水平实体甲板接触 | `docs/physical_deck_theory.md` |
| 倾斜实体运动甲板 | `docs/physical_deck_attitude_theory.md` |
| 模仿学习与普通 BC+PPO | `docs/imitation_hybrid_paper.md` |
| checkpoint 选模与 policy drift | `docs/checkpoint_selection_and_policy_drift.md` |
| actor-preserving PPO | `docs/actor_preserving_ppo.md` |
| stochastic Sea-State benchmark | `docs/sea_state_benchmark.md` |
| Fixed-Stage PX4-compatible hierarchical RL | `docs/px4_compatible_hierarchical_rl_theory.md`、`benchmarks/px4_hierarchical_smoke/`、`benchmarks/px4_hierarchical_training/` |
| 第一创新点长期路线 | `docs/first_innovation_hierarchical_landing_plan.md` |
| Continuous-Stage + Terminal-Attitude Theory Gate | `docs/continuous_stage_terminal_attitude_theory.md` |
| 文献综述与研究路线 | `docs/literature_review_ship_landing_rl.md`、`docs/literature_comparison_matrix.md` |
| benchmark 数据 | `benchmarks/` |

文献路线用于研究建议，不代表项目交付承诺。

## 当前客观限制

- 已新增独立 JONSWAP stochastic Sea-State benchmark，但 vessel response 仍是可解释 surrogate，不是实测 RAO；尚未覆盖 yaw、完整水动力和六自由度船舶动力学。
- 策略使用仿真中的精确相对状态，尚未加入视觉估计误差、延迟、丢帧和传感器噪声。
- demonstration 只保留 teacher 成功回合，对分布外扰动与失败恢复的覆盖有限。
- 接触、旋翼气动和船体运动仍是仿真模型，尚未完成系统辨识或实机闭环验证。
- 当前视频由 headless 离屏渲染生成，manifest 中仍明确记录 `human_review_completed=false`。

## 历史未完成事项（不是当前执行计划）

以下旧路线仅作为历史记录。当前执行范围和训练 gate 以最终研究目标及本轮验收结论为准。

- 扩大 Sea-State zero-shot 多 seed 评估，并在安全 envelope 内确定可复现的 distribution-shift degradation boundary。
- 加入动力学随机化，并用实测数据完成系统辨识。
- 接入 ArUco 相对状态估计，建模噪声、延迟、丢帧和状态历史。
- 当前 3D-action PX4-compatible M2 已完成 Reference Adapter、PX4-like controller、1/16-env smoke、zero-action baseline、S0/S1 PPO diagnosis、D0 reward audit 与 D1 reward-gating sanity；D1 最终仍 **FAIL**，因此正式冻结为 Fixed-Stage baseline。
- 第一创新点 S1 只完成 Continuous-Stage + Terminal-Attitude Theory Gate；下一步必须先实现 pure mathematical stage/attitude guidance utilities + unit tests，只有 pure-math、新 task、1/16-env smoke、off-center rotating benchmark 与 64-env sanity 逐级 PASS 后才允许长训。
- PX4 deployment 优先验证 Route A（velocity-level + attitude-shaping acceleration/feedforward guidance）；如果 source/SITL 证据表明不可行，再切换 Route B（terminal attitude-setpoint fallback）。当前不得声称 Route A 已由真实 PX4 验证。
- 建立 PID 与 NMPC baseline，统一成功定义和评估预算后比较。
- 推进 Sim-to-Real；完成状态策略实机验证后，再研究后续视觉策略。
