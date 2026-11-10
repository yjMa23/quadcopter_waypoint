# CPU Reference Landing Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Use subagent-driven development only when available and it reduces work; do not duplicate simulator runs. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 5090 主机上交付一个可复现、只通过公开 env.step(action) 运行、具有物理时间评价与终端接触保持流程的 CPU 参考着陆任务，并完成有界 PPO 更新/保存/加载/恢复验证。

**Architecture:** 保留 Isaac Lab Direct 工作流、现有四维高层动作和 PX4-like controller，不重写物理引擎或 PPO。保留所有历史任务默认语义；新增一个薄的 ReferenceLoop v1 任务，复用已修正的 CPU 甲板驱动，只承载新版观测、物理时间评价和显式终端控制生命周期。正式 runner、规则基线与训练器都使用同一个 env.step；现有私有状态诊断脚本只作为诊断证据。

**Tech Stack:** 本机已安装 Isaac Sim 5.1 / Isaac Lab 2.3.2 工作树、Python 3.11、PyTorch、隔离 rl_games 1.6.1；具体版本以执行时读回为准，不升级共享环境。

**Spec:** `docs/RL_PROJECT_FINAL_RESEARCH_TARGET.md`、`docs/native_reset_resolution.md`，以及本计划的“决策与边界”。本计划落实已讨论的 CPU 参考闭环，不改变论文主线，不重新宣布 Continuous-Stage 为必做创新。

## 决策与边界

- 项目 `/home/wlsea1/quadcopter_waypoint`；计划检查基线 `732bdb5`，原分支 `fix/physics-rate-deck-contact`。执行时重新确认，不硬重置到该提交。
- 当前 CPU full/partial reset 已通过；不要重复寻找 reset 修复方案。仍验证其回归。
- 当前 GPU readback 候选 mixed gate 失败；本轮不升级、调试或优化 GPU 物理，不迁移引擎。
- 本轮是可执行参考闭环，不承诺完整海况成功率、真实 PX4 等价或实机安全。
- 新任务 ID：`Isaac-Quadcopter-ShipLanding-Px4ReferenceLoop-Direct-v1`。历史 ID、默认物理模式、checkpoint 与 benchmark 均不静默改变。
- 默认 `deck_motion_mode=physics_rate_kinematic_v1`、CPU dynamics、physics/controller 100 Hz、policy 25 Hz。小规模 PPO 初次也用 CPU learner，避免混合设备掩盖管线问题。
- 同一任务版本内固定物理参数、几何、质量、惯量、材料、接触力阈值、安全速度/角度阈值。不得靠调低验收要求使结果通过。
- 允许在**新任务**内实现下述参考选择和终端卸载流程；这是显式版本化的行为变化，不是“旧控制器原封不动已通过”。原有低层控制增益与奖励系数不搜索、不调参。
- 新版 `support_hold_s=0.12`、`unload_duration_s=0.40`、`retention_hold_s=1.00`。前者沿用现有分层任务的名义保持时间；后两者是本轮仿真工程配置，不是实机推荐值。测试前冻结配置；参数若因真实设计缺陷需要修改，记录原因并重跑对应矩阵，不事后改阈值保留旧 PASS。
- 不训练旧 S7、不执行 S8/SITL、不恢复旧 Direct RL teacher 到新动作空间、不做大规模 PPO。授权的学习任务仅为本计划 Task 6 的更新链路 smoke。
- 只生成本计划、一个最终验收报告及一个证据目录；不为每个发现再增加一套路线图或 gate 命名体系。
- 新增/修改函数写简洁英文 docstring，说明单位、坐标、时序、限制。业务实现前先写能暴露缺陷的行为测试；拒绝仅匹配源码字符串的验收。
- 当前用户请求是制定计划：计划编写阶段不实施。Codex 接到执行提示后直接按本计划实施，不再次输出一份替代计划后停止。

## Review Focus

1. 自动 reset 后返回的是新 episode observation，终端记录必须先锁存；测试覆盖 timeout、failure、success 三条正常 env.step 路径。
2. physics sample 必须恰好消费一次；最后一个子步不能丢，reset 前样本不能计入新 episode；Task 3/4 覆盖重复 sample、部分 reset、decimation 边界。
3. 已支持不等于最终成功；卸载或保持期间失接触与硬碰撞不能被曾经成功位掩盖；Task 3/4 覆盖这些序列。
4. 长度相同不代表 checkpoint 兼容；Task 2/6 校验 task/observation/action/physics/evaluator 指纹，禁止静默加载旧 22D checkpoint。
5. 缺历史资产、GPU 未验收与当前 CPU 功能是独立状态；Task 1/7 分列，不删测试、不造历史资产、不把旧 GPU smoke 当新 GPU PASS。

## 当前确认事实与必读文件

当前 `scripts/rl_games/train.py` / `play.py` 硬编码 `~/IsaacLab`，而本机实际 Lab 根为 `/home/wlsea1/aa-workspace/IsaacLab`。两入口对官方脚本做字符串替换，但未验证替换次数。

`compare_physics_rate_drone_contact.py` 的 oracle-off 仍在触地前覆盖私有姿态参考；其成功不是正式动作接口原路径已通过。保留该脚本与证据，不将它改名为正式基线。

SeaState stochastic 覆盖 `_update_pad_motion()`，目前仍 policy-rate 推进/绝对写入。不要把 stochastic 与新物理模式直接组合，本轮明确拒绝该未支持组合。

还需阅读：
- `scripts/rl_games/train.py`、`play.py`、`eval_metrics.py`、`check_physics_rate_task_integration.py`；
- `utils/deck_kinematic_motion.py`、`continuous_landing_stage.py`、`px4_reference_adapter.py`、`vectorized_px4_like_controller.py`；
- PhysicalDeck / PhysicalDeckAttitude / Px4Hierarchical / Px4ContinuousStage 的 reset、observation、action、done 链；
- 安装的 `DirectRLEnv.step` 及 `isaaclab_rl/rl_games/rl_games.py`，确认真实调用顺序和 timeout 传播；
- `benchmarks/native_reset_fix_20261110/original_assets.sha256`、`scripts/rl_games/requirements_physics_rate_tests.txt`。

下文短路径 `PKG` 指 `source/quadcopter_waypoint/quadcopter_waypoint`。

## Task 1 — 固定执行环境、分支与资产清单

**Files:** 复用隔离依赖、`original_assets.sha256`；最终只新增 `benchmarks/cpu_reference_loop_v1/<run_id>/manifest.json` 和资产检查结果。不改历史 checkpoint 测试。

- [ ] 检查指令、git status/HEAD、正在运行的 Isaac 进程和 GPU 使用。不得杀死其他项目进程。
- [ ] 在当前目录新建 `feat/cpu-reference-landing-loop`；若已存在，核对该分支来源后续做，不强制覆盖。允许本计划是唯一已知未跟踪文件，将其纳入计划提交；其他用户修改保留，不擅自 stash/reset。
- [ ] 固定命令环境（执行时核实路径）：

```bash
cd /home/wlsea1/quadcopter_waypoint
export TASK_PY=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
export PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
```

- [ ] 核对隔离依赖 pin，不安装到 active-adaptation 的共享环境，不升级 Torch/Sim/Lab。记录 Python、Lab commit、包版本、GPU/driver、physics/learner device。
- [ ] 检查四个原始资产：`logs/imitation/behavior_cloning/bc_init_rlgames.pth`、`best_bc.pth`、`logs/imitation/expert_dataset/manifest.json`、`logs/imitation/actor_preserving_ppo/bc_init_separate_formal_lambda50.pth`。原件已在旧主机 `/home/j/Isaac_RL_Projects/quadcopter_waypoint` 定位；仅通过现有授权连接/可达传输通道复制并核对记录的 SHA-256。不猜地址、不开放无鉴权服务、不造替代资产。
- [ ] 通道不可用时输出缺失路径和校验清单，标记 `historical_assets=MISSING`，继续其余不依赖资产的任务。全量结果仍真实报告失败；不得 skip/ignore 后称全通过。
- [ ] 保存起始 `python -m pytest -q tests` 结果和精确失败清单；已有报告不替代本轮基线执行。运行无需 Isaac 的测试时不启动 Kit。

**Exit:** 环境路径可用、分支安全、依赖和资产状态清晰。资产传输权限是唯一可独立标记的外部阻塞，不能因此停止 CPU 功能开发。

## Task 2 — 修复正式 launcher，并拒绝未支持组合

**Files:** Modify `scripts/rl_games/train.py`、`play.py`；Create `scripts/rl_games/_isaaclab_launcher.py`、`tests/test_rl_entrypoints.py`。Modify SeaState 配置验证（最小 guard），其测试加到已有 `tests/test_sea_state_task_contract.py`，不拆出重复测试文件。

**Interfaces:** `resolve_isaaclab_root() -> Path`；`prepare_official_script(source: str, role: str) -> str`。模块导入不得启动 Kit。

- [ ] RED：测试显式 ISAACLAB_ROOT 优先、非法路径给出清晰错误、无显式路径时从已安装包解析实际仓库根（验证官方脚本存在）再尝试 legacy home 路径；不硬编码 wlsea1 到通用 launcher。
- [ ] RED：必要替换锚点缺失或重复应报错，绝不能无声遗漏任务注册或 agent 注入；train/play 两条路径覆盖。
- [ ] 实现最小 resolver/严格 patch。保留 AppLauncher 先于 USD/task import 的顺序。此次可保留受测字符串注入，不同时复制整份官方 trainer 或重写训练框架。
- [ ] 增加 guard：`sea_state_mode=stochastic` 与 `physics_rate_kinematic_v1` 组合明确拒绝并说明未资格化；旧 stochastic 默认和 compatibility 不改变。
- [ ] GREEN：运行新增单测；分别用正确环境运行 train/play `--help`。帮助通过只是入口检查，不能代替后续真实训练。
- [ ] 提交 `fix: make RL entrypoints portable and guard unsupported motion combinations`。

## Task 3 — 纯逻辑物理时间评价器

**Files:** Create `PKG/utils/landing_lifecycle.py`、`tests/test_landing_lifecycle.py`。

**Interfaces:**
- `LandingLifecycleCfg(support_hold_s=0.12, unload_duration_s=0.40, retention_hold_s=1.00)`。
- `LandingLifecycle(num_envs: int, device: str, cfg: LandingLifecycleCfg)`。
- `reset(env_ids: Tensor, sample_id: int) -> None`，仅清除选中环境。
- `update(sample_id: int, dt: float, contact: BoolTensor, safe_contact: BoolTensor, fatal: BoolTensor) -> dict[str, Tensor]`，每输入来自一个已经完成的物理区间。
- `snapshot(env_ids: Tensor) -> dict[str, Tensor]`，返回 clone，终止后不被 reset 覆盖。

**State contract:** 四个阶段 `FLYING / SUPPORT_CONFIRM / UNLOADING / RETAIN`，成功/失败是独立锁存事件。原始 contact/safe_contact/fatal 不被滤波修改。首次触地、首次 support、最终确认及最长接触分别记录。

- [ ] RED：0.01 s 下连续 11 个 safe 样本不进入 UNLOADING，第 12 个进入；相同总时长用 0.005 s 仍一致。支持确认计时只累积连续 safe_contact，任一 unsafe 样本归零。
- [ ] RED：同一 sample_id 重复调用无额外计时/事件，倒序样本拒绝；部分 reset 后不再次消费旧 episode 样本，未 reset 行不受影响。
- [ ] RED：support 事件不终止 episode；卸载完成后必须在 RETAIN 连续安全保持 1.00 s 才成功。进入 RETAIN 的卸载完成样本不得重复算作完整保持区间。
- [ ] RED：SUPPORT_CONFIRM 失接触回到 FLYING；UNLOADING 失接触记 `contact_lost_during_unload` 并失败；RETAIN 失去 safe_contact 记 `retention_failed` 并失败。本轮不引入接触后自动复飞，失败终止不能伪装成稳定保持。
- [ ] RED：fatal 与可能成功同一个子步时 failure 优先；未触地全程悬停不能成功；真实主动分离必须失败；记录的历史“曾经支持”不能掩盖之后失败。
- [ ] GREEN：实现状态机与 SI 时间累计，使用合理浮点比较但不增加接触宽限。原始阈值来自既有任务；本模块不根据算法调阈值。
- [ ] 提交 `feat: add physics-time landing lifecycle evaluator`。

## Task 4 — 新版薄任务：正式时序、显式参考与终端卸载

**Files:** Create `PKG/tasks/direct/quadrotor_ship_landing_px4_reference_loop/__init__.py`、`quadrotor_ship_landing_px4_reference_loop_env.py`、`agents/rl_games_ppo_cfg.yaml`；必要的公共 hook 只最小修改 ContinuousStage。Create `tests/test_reference_loop_contract.py`（纯 schema/配置/版本行为）；在 Task 5 的 runner 中完成真实仿真检查。

**Interfaces:** 新任务注册为 `Isaac-Quadcopter-ShipLanding-Px4ReferenceLoop-Direct-v1`，继承现有 ContinuousStage；不复制旧任务整文件。暴露正常 `reset/step` 和 episode info，不要求 runner 使用 `_pre_physics_step/_apply_action/_get_dones`。

**Observation schema (`reference_loop_obs_v1`, 42D):**
- `[0:22]` 保留 ContinuousStage 原22维顺序；
- `[22:25]` 机器人底部接触代理点相对目标甲板表面点的位置误差，甲板系 m；z 为有符号 clearance；
- `[25:28]` 上述接触点相对表面速度，甲板系 m/s；
- `[28:31]` 上次实际滤波后的甲板相对速度参考，m/s；
- `[31:35]` 上次姿态参考，世界系 wxyz，规范化与符号连续；
- `[35:39]` 终端四阶段 one-hot；
- `[39:42]` support 累计秒、retention 累计秒、卸载比例（0..1），计时有上界。

这42维是本轮新接口决策，目的是公开规则基线所需接触误差和控制链的关键历史/终端状态；不是“已证明最优观测”或完全 Markov 的理论声明。规则基线与 RL 获得相同 policy observation。绝不复用旧22维归一化或 checkpoint。

**Action schema:** 仍为 `[v_rel_t1, v_rel_t2, v_rel_n, stage_action]` 的四维归一化动作，复用已有映射、滤波、限幅。终端卸载与保持期间由显式状态机接管执行器，记录 ignored-action fraction，不能隐藏动作被接管事实。

- [ ] RED：验证新观测维度/顺序/单位、reset 有限性、checkpoint 语义不匹配拒绝、legacy 配置未变。
- [ ] 接入 Task 3。每个已完成 physics sample 恰好更新一次；不复制整个 DirectRLEnv.step。当前安装顺序可采用：下一次 `_apply_action` 入口消费上一已完成区间，`_get_dones` 入口补齐本 policy 最后区间，以全局 physics counter 去重。必须注意 counter 在 `_apply_action` 之前递增，因此两位置分别对应 counter-1/counter；reset 将消费游标置为当前已完成 counter。用真实 env.step 验证，不能只靠 mock。
- [ ] 新版 reference 在 FLYING/SUPPORT_CONFIRM 使用正常速度控制姿态，不提前混入不可执行的甲板法向姿态；这是显式 `reference_loop_v1` 行为，不通过 runner 私自覆写。不改变低层 PID/gain。
- [ ] 连续 support 达到0.12 s后锁存当时实际施加的推力/力矩，UNLOADING 在0.40 s内平滑降为零，然后 RETAIN 以零 wrench 观察1.00 s。只控制施加的 wrench，不写机器人 pose/twist，不锁碰撞，不改变重力，不使用 oracle。
- [ ] UNLOADING 接触丢失按本轮定义失败，不能在没有恢复契约时突然重启飞行输出。强调此策略仅为仿真参考，不具备 PX4解锁/停桨/实机部署结论。
- [ ] 新版 success 仅由完整生命周期产生；旧 settle 只作 shadow metric，不能触发新版自动 reset。reward 系数沿用，landing bonus 绑定新版 success，此语义变化记录为新 task/evaluator 版本。
- [ ] 碰撞/安全失败正确 terminated；外部时间上限按任务定义正确 truncated；episode 终端信息在自动 reset 前 snapshot。核对 rl_games wrapper 的 time_outs 传播，不笼统写 `done=True`。
- [ ] 验证先前 native reset修复仍用于新任务，重排 `[15,1]` 不推进/改变其他14个环境。旧 CPU integration 与旧 GPU smoke 只作为旧行为回归。
- [ ] 提交 `feat: integrate versioned CPU reference landing task`。

## Task 5 — 公开接口规则基线、单一运行入口与固定矩阵

**Files:** Create `PKG/utils/reference_landing_baseline.py`、`scripts/rl_games/run_reference_landing.py`、`tests/test_reference_landing_baseline.py`。只维护这一个正式 run/eval runner；旧诊断脚本保留原用途。

**Interfaces:**
- `reference_action(observation: Tensor[N,42], config) -> Tensor[N,4]`，只读取公开 policy observation，不读取 task 私有状态/未来轨迹/seed。
- Runner CLI：`--profile {static_easy,translation_easy,heave_easy,mixed_nominal}`、`--policy {baseline,checkpoint}`、`--num_envs {1,16}`、`--episodes N`、`--seed`、`--output-dir`、`--video`、AppLauncher 标准参数；checkpoint 模式要求 `--checkpoint`。
- 同一 runner 增加 `--check-integration` 执行新任务 reset/自动终止测试，不另起平行脚本框架。

**Baseline:** 使用公开甲板系位置/速度反馈生成水平参考（初始 kp=0.8 s^-1、kd=0.3）；安全对准后生成有界下降参考，near-contact 不继续无界增加下降速度。复用已有动作映射/阶段限幅的逆映射，测量实际解码后的参考，不把 body/world/deck坐标直接混用。阶段由当前误差和当前阶段状态决定，不依赖绝对仿真步号的逐seed手工脚本。进入终端接管阶段仍返回合法动作但不能越权修改参考或 wrench。

**Profiles:** 以下是预先定义的工程小任务，不代表任务全集；放在新版任务/runner配置中，不在 reset 后由 runner 写私有状态。
- static_easy：平坦静止甲板，初始 clearance=0.25 m、XY误差每轴不超过0.02 m、初始相对线角速度为0。
- translation_easy：其余同上，甲板世界X匀速0.10 m/s；机器人初始匹配接触点速度。
- heave_easy：无平移/倾斜，升沉幅值0.03 m、频率0.20 Hz，初相位由seed采样，机器人匹配初始接触点速度。
- mixed_nominal：沿用现有解析 nominal 轨迹范围，仅切换新任务/评价/参考版本。开发seed145/146/147，不声称它们是独立测试集。

- [ ] RED：基线动作范围、坐标符号、同观测同动作、远离对准不下降、近接触下降限幅、终端阶段不越权。
- [ ] GREEN：规则函数和 runner 只通过 observation/actions/env.step 运行；禁止手动 `_apply_action`、替换 `_attitude_reference_wxyz`、机器人状态注入、停机后强制粘住。初始状态分布由环境公开profile配置产生。
- [ ] 正式运行结束必须输出 `summary.json`、逐episode `episodes.csv`、命令/配置manifest。runtime_error存在或summary失败时顶层执行器必须判失败，不能只信Kit退出码。
- [ ] `--check-integration`：1/16-env 各10轮完整/部分reset，256次正常step，覆盖成功、失败、timeout自动reset；未reset环境状态/时钟/控制记忆保持一致。
- [ ] 固定成功回归：static_easy、translation_easy、heave_easy 各seed145/146/147、每seed1个episode，共9个明确小任务；必须走完 support→unload→retention 并成功。不是成功率benchmark。可修基线/接口真实缺陷，不能删失败seed/改场景使结果变绿。
- [ ] mixed_nominal 运行相同3个开发seed，完整记录结果和失败原因，本轮不把3/3设为硬要求；不允许只输出成功视频。
- [ ] 16-env 用三种easy profile各运行至少32个完成episode，验证批量与自动reset均可执行，报告每profile实际成功率与全部失败。
- [ ] 输出至少一个完整成功视频；mixed存在失败时保存对应失败轨迹与视频，视频区分baseline/checkpoint、CPU、oracle=false和版本。ffprobe及完整解码后检查关键帧。
- [ ] 提交 `feat: add public-interface baseline and reproducible landing runner`。

## Task 6 — 有界 PPO 更新、保存、加载与恢复

**Files:** 新任务 PPO cfg；现有 train/play/eval必要小适配；Task5 runner加载checkpoint；新增纯 checkpoint/version测试合入 `tests/test_reference_loop_contract.py`。不新造算法。

**Budget:** 16 CPU env、horizon_length=24、minibatch_size=384，沿用64-64隐藏层、现有PPO其它初始超参；1个训练seed42，最多5次更新后保存；恢复到最多再2次更新。不 sweep，不提高预算掩盖问题。

- [ ] 只有 Task3物理时间评价、Task4/5真实reset与9个easy功能用例通过后才开始这一步。历史资产缺失不阻塞从零训练新版任务；旧S7仍不被解锁。
- [ ] 从零初始化42D→4D新策略，环境用static_easy。精确记录更新前actor/critic参数、观测归一化、优化器状态与随机状态。环境device和agent config的device/device_name显式设cpu；`--device cpu`本身不保证learner也在CPU。
- [ ] 使用正式 `train.py` 运行限定更新，记录rollout形状、有限reward/advantage/value/loss、梯度范数、KL/entropy/clip fraction、actor/critic参数变化及实际更新数。只看到日志/进程退出不能作为学习链路PASS。
- [ ] 保存绑定task、obs/action/physics/evaluator/schema版本与完整配置的checkpoint/sidecar manifest。rl_games新任务配置使用继承/注册机制，不能让默认Hydra agent入口指向旧任务。
- [ ] 在新进程通过正式runner加载、确定性推理，检查固定观测的动作与保存前一致；冻结evaluation归一化，确认没有双重归一化或加载旧RMS。
- [ ] 在新进程恢复优化器、epoch、归一化状态，确认不是重新从0训练，再进行最多2次更新。环境episode不要求位级接续；报告“优化器/训练状态恢复”，不伪称整个仿真轨迹精确恢复。
- [ ] 通过上述检查即 `training_pipeline=PASS`。随机小训策略不要求着陆成功，不把管线通过当作策略学会；规则基线成功与训练策略结果分别列出。
- [ ] 若正式wrapper对timeout的具体实现存在偏差，补最小回归并修复项目适配，不绕过真实wrapper使用假的done数据。
- [ ] 提交 `test: verify bounded PPO checkpoint roundtrip and resume`。

## Task 7 — 一次全量复核与交付

**Files:** Update README当前入口；Create `docs/cpu_reference_loop_acceptance.md`。结果只写本轮证据目录，不改旧报告结论。

- [ ] 执行所有相关单测、新版1/16env integration、9个easy功能场景、mixed开发矩阵、PPO往返验证；保存命令、stdout/stderr、JSON/JUnit。先定向回归，每个小改动不重跑整套仿真；最终再全量。
- [ ] 运行 `"$TASK_PY" -m pytest -q tests`，不ignore/skip历史文件；若资产未恢复，逐项报告原来的资产失败，代码失败与资产失败分列。资产已恢复则原测试必须通过，不伪造fixture。
- [ ] 运行旧 CPU reset 1/16-env与既有旧GPU smoke做兼容检查。旧GPU smoke通过不能升级新GPU能力状态。
- [ ] 检查 git diff --check、新增函数注释、异常恢复、未授权路径/依赖变更；可用时做一次独立代码审查，修复实质问题，不反复形式审查。
- [ ] README只增加一个正式任务/runner入口和版本边界，不扩写另一套长期路线。
- [ ] 最终按实际结果输出：entrypoints、CPU runtime/reset、physics-time evaluation、easy baseline、mixed diagnostic、PPO pipeline、historical assets/full regression、GPU acceleration。不要用单个笼统BLOCKED掩盖已完成交付，也不能忽略任何失败宣布完整PASS。
- [ ] 提交验证后的本轮工作，报告起止commit与所有提交、可运行复现命令、成功/失败视频路径、剩余外部阻塞；不自动合并、不推送。

## 验收入口约定（Task 5/6 实现后必须可运行）

```bash
# 新增单测（以下文件由本计划创建，当前还不存在）
"$TASK_PY" -m pytest -q tests/test_rl_entrypoints.py tests/test_landing_lifecycle.py \
  tests/test_reference_loop_contract.py tests/test_reference_landing_baseline.py

# 正式任务集成与功能基线，不调用旧诊断runner
"$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu \
  --check-integration --num_envs 16 --profile static_easy --policy baseline \
  --output-dir "$RUN_DIR/integration_16env"
"$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu \
  --profile static_easy --policy baseline --num_envs 1 --episodes 1 --seed 145 \
  --video --output-dir "$RUN_DIR/static_145"

# Train的Hydra profile键必须按新任务实际配置保存为可复制命令；不得猜键后只跑help。
# 最终commands.sh须包含5次更新、checkpoint加载、再2次恢复更新的完整实际命令。
```

`RUN_DIR` 在执行时设为本轮唯一证据目录，不覆盖旧结果。JSON中的backend、协议、schema、原始失败原因必须可追溯。

## 执行节奏与禁止事项

普通代码bug、路径错误、shape问题、缺失返回字段等在本轮定位修复，不将每个错误升级为需要用户再次确认的“下一轮”。每个Task采用先失败测试→最小实现→针对性验证→提交的闭环。完成后继续下一个已授权Task。

停止并诚实报告只适用于：外部权限/资产不可达、必须破坏共享环境、需要重写物理引擎/扩大研究范围，或无法在已定义边界中验证根因。资产不可达不阻止其他Task；GPU不属于本轮工作。任何功能失败都不能靠固定成功位、隐藏接触丢失、跳过seed、修改旧benchmark或无限增加PPO迭代消除。

本轮完成的含义是：一个新版CPU任务、一个公开运行入口、一套统一评价、一条真实规则基线和一次可重现的训练往返。不是论文全部完成，不是GPU资格化，不是实机着陆控制器验收。
