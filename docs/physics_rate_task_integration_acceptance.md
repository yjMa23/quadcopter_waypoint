# Physics-rate drone task integration — 2026-11-10

**完整任务接入未通过：CPU 首 episode 运动成立，但 reset velocity/reference isolation 受阻。GPU acceleration 仍未完成。**

分支 `fix/physics-rate-deck-contact`，起点 `3b0d3d6`。上一轮证据核对校验和、6 个资格测试后提交为
`ddc7fd3` — `experiment: qualify CPU deck targets and record GPU backend blockers`。
该提交不是 GPU 修复通过。仓库没有实体 `AGENTS.md`，执行对话中提供的指令。
研究边界仍以 [最终研究目标](RL_PROJECT_FINAL_RESEARCH_TARGET.md) 为准。

| 独立项目 | 状态 | 实际证据 |
| --- | --- | --- |
| CPU reference | PASS，保留上一轮结论 | 六场景、1/16-env，支持接触和主动分离均通过冻结 gate |
| GPU candidate | FAIL；GPU acceleration 未完成 | 单场景 GPU dynamics + CPU readback；平移/升沉成立，六场景的 mixed 有 2 次接触中断；不再运行 16-env |
| 真实任务接入 | INCOMPLETE / RESET BLOCKED | CPU 首 episode 的运动、时钟、target 和真实 env.step 成立；完整及部分 reset 的 native twist/首次 reference 隔离失败，最终代码明确拒绝此 reset |
| 控制器着陆表现 | FAIL / 未 settle | 同一 CPU 后端的旧/新、oracle on/off 四组均未成功 settle；不进入控制器重设计 |

## 依赖与完整回归

原项目 `setup.py` 只声明 `psutil`，没有锁定 rl_games。本机 Isaac Lab
`source/isaaclab_rl/setup.py` 要求 `isaac-sim/rl_games@python3.11`。
本轮隔离安装 `rl_games 1.6.1`，实际 Git SHA：
`6b3534f29568158e9e29ec8bf83cc88fce5f0cae`。
安装位置是项目 `.deps/physics-rate/site-packages`，通过进程 `PYTHONPATH` 启用；
安装使用 `uv pip --target`，没有安装到 active-adaptation 共享环境。
安装命令固定 `--no-deps` 的 rl_games 及所需库；jsonschema 的依赖也只写隔离层。
网络全量 clone 因仓库资源过大被终止，最后使用 sparse clone 获取匹配代码，源码工作区干净。

实际版本与全部隔离包见 [environment.json](../benchmarks/physics_rate_deck_contact_20261110/environment.json)，
可重装 pin 见 [requirements_physics_rate_tests.txt](../scripts/rl_games/requirements_physics_rate_tests.txt)。
Torch 保持 `2.11.0+cu128` / CUDA `12.8`；Isaac Sim 保持 5.1，
Isaac Lab 保持 `37ddf626871758333d6ed89cf64ad702aef127d0` 且工作区干净。
没有修改共享 Isaac 源码，也没有升级 Torch、Sim 或 Lab。

完整运行 `python -m pytest -q tests`，没有 ignore/skip 文件：
**228 passed，21 subtests passed，4 failed，14 个既有 Torch JIT deprecation warnings**。
此前 6 个文件全部恢复收集。失败均在 `test_actor_preserving_checkpoint_migration.py`：

- `test_shared_to_separate_migration_preserves_actor_rms_and_parity`
- `test_frozen_actor_preserving_checkpoint_metadata_remains_readable`
- `test_migration_is_deterministic_for_critic_seed`
- `test_migration_refuses_overwrite_and_invalid_source`

缺失的历史输入为 `logs/imitation/behavior_cloning/bc_init_rlgames.pth`、`best_bc.pth`、
`logs/imitation/expert_dataset/manifest.json` 和
`logs/imitation/actor_preserving_ppo/bc_init_separate_formal_lambda50.pth`。
没有制造替代 checkpoint，也没有改写这些测试。**全量回归未通过**。
新增 target/index/backend/reset guard 行为测试为 4 passed；上一轮资格测试保留。

## 唯一 GPU 候选及停止

候选不是两个 CPU/GPU 物理场景。启动顺序为：
构造 CPU tensor 的 `SimulationContext` → 设置同一场景 GPU dynamics / GPU broadphase →
设置 cudaDevice=0、suppressReadback=False → 创建实体 → `sim.reset()` → 读回实际设置。
安装源码证实 `set_physics_sim_device("cuda:…")` 会设置 suppressReadback=True；
本候选在所有 context device 初始化调用之后、物理启动之前完成配置，没有运行中切换。
实际配置未被覆盖，因此没有使用第二次顺序修正机会。

| 启动后实际值 | GPU candidate | 选用 CPU reference |
| --- | --- | --- |
| GPU dynamics | true | false |
| Broadphase | GPU | MBP |
| suppressReadback | false | false |
| Tensor/target device | cpu | cpu |
| Tensor frontend | Torch（Lab 创建 torch view；原始数据为 CPU Torch tensors） | `omni.physics.tensors.impl.frontend_torch` |
| Native view backend module | `omni.physics.tensors.bindings._physicsTensors` | 同左 |

先运行 1-env translation/heave，再运行原六场景；轨迹、几何、质量、材质、求解参数、
测量限与主动分离检查原样保留。支持场景的 B 平移/升沉/旋转均跟踪成立，
位置误差 0、最大姿态误差约 1.88e-9 rad、最大角速度差分误差约 9.41e-8 rad/s。
但 mixed 接触占比为 **0.9928571428571429**、最长连续支持 2.32 s、接触丢失 2 次，
未满足必须连续接触的 gate。主动分离检测成立。不能因运动正确就认定接触验收通过。

按停止条件结束候选，没有继续 GPU 16-env、其他 GPU 路线或性能测量。
CPU 16-env 的正确性证据不代表 GPU 高并行性能通过。

## 最小接入的范围与时间语义

现有 attitude task 增加显式 `deck_motion_mode`：旧默认 `policy_rate_absolute_v0`；
实验模式 `physics_rate_kinematic_v1` 只接受通过六场景的 CPU 后端，其他设备/实际场景设置立即报错。
hierarchical/continuous-stage 仅改必要的参考采样和 physics action 驱动点，没有复制环境。

- policy 保持 25 Hz，controller/physics 保持 100 Hz，dt=0.01 s，decimation=4。
- 新时钟只在每次 `_apply_action` 的 physics 路径推进，policy 边界只读取当前 solved state。
- reset 写初始化绝对 pose，并以 full-view xyz/xyzw 缓冲和指定索引 seed 同位 target；
  运行时只提交下一 physics endpoint，不写 runtime pose/velocity。
- command/target cache 与原始 PhysX actual state 分开。新观察和参考读取当前 solved pose/twist，
  世界系单位为 m、m/s、rad/s；wxyz/xyzw 仅在 API 边界转换。
- 安装版本首次 target 会被待处理的 USD startup transform 覆盖；最小场景将 B 放在首位也复现。
  构造后、episode 初始化写入前 `flush_changes()` 解决首次步问题。
  初版回调实验未通过，最终使用任务既有 `_apply_action` 路径，未保留回调。
- reset 中先保留父类采样的轨迹参数，再读取实际速度；避免 CPU 初始零速度把平移参数抹掉。
  四组实验的全部采样轨迹参数逐项相等。

以上运动检查在真实无人机 1-env 成立，随后真实 16-env 的 env.step、重排索引 `[15, 1]`、
其余 14 个环境的 pose/clock/target/robot 隔离也成立。
**这些检查不是完整 reset 通过。**

## 精确 reset 阻塞与最终拒绝行为

评审补充检查发现：安装版本 CPU 的 kinematic velocity setter 会被 PhysX 拒绝。
reset 的绝对 pose 和同位 target 不会立即清除 native view 的上一 solver interval twist。
例如 env15 在 reset 前后均读到：

```text
[0.14646053, 0.07491112, -0.05251765, 0.03030135, -0.02271133, 0.00042277]
```

而新轨迹第一个实际 solver interval 的速度已经不同。
未防护时，初始 observation 和首次 25 Hz held reference 会依赖上一 episode 的速度。
不能用 command cache 的零速度冒充 raw actual，也不能插入全局额外 solve 来推进未 reset 的环境。
原始 native carry 与第一次正确 solver interval 记录在
[reset_native_carry_evidence.json](../benchmarks/physics_rate_deck_contact_20261110/reset_native_carry_evidence.json)。
早期 harness 的宽泛 PASS 标签被评审拒绝，最终验收状态已纠正，未用其作为完整 reset 证据。

最终代码在任何 pose/clock/target reset 写入之前检查 selected native twist；若非零，明确报错：

```text
CPU kinematic reset twist isolation is unsupported: native previous-interval twist remains;
refusing to initialize a new episode with a stale held reference
```

最终 1-env 完整 reset 和 16-env 部分 reset 最小复现均为 **BLOCKED**。
初始静止 reset 和首 episode target 路径可用于本轮诊断，但 v1 不是可训练、完整 reset-qualified task。
测试验证拒绝行为不代表 reset 目标已经完成。没有放宽任何验收阈值。

## 真实无人机旧/新对照

CPU / seed145，无 checkpoint、无学习。沿用原 contact-retention diagnosis 的 action、
接触前 velocity attitude / 接触后 production terminal reference、首次接触 angular oracle、
第一次丢失后停止 oracle 和至少 8 个物理样本后在 policy end 停止的协议。
初始化给两组相同解析平移速度，保留一次零 wrench 的准备 solve；新时钟也为该 solve 推进。
每组统计窗口截止于原诊断停止条件，最长接触不是无限时长稳定性结论。
CPU 旧模式 kinematic velocity 写入仍被底层拒绝，其缓存 twist 不能与 GPU 旧模式视作完全等价。
旧组最大 policy 边界 pose jump 为 0.54575 m，包含 CPU 初始 kinematic target 恢复造成的启动跳变，
不将这个最大值解释为稳态 policy 周期的典型跳变量。原始轨迹与差分速度保留，不据此宣称 GPU 行为等价。

**oracle on = DIAGNOSTIC ONLY / NON-DEPLOYABLE**，包括以下所有 oracle 指标。
oracle off 沿用既有诊断 reference/controller，没有调参。

| 模式 | Oracle | 首接触 policy/substep | 最长连续接触 s | policy 边界丢失 | 最大原 settle count | 成功 settle |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 旧 CPU | on，DIAGNOSTIC ONLY / NON-DEPLOYABLE | 156/2 | 0.02 | 2 | 1 | false |
| 新 CPU | on，DIAGNOSTIC ONLY / NON-DEPLOYABLE | 79/1 | 0.04 | 1 | 2 | false |
| 旧 CPU | off | 156/2 | 0.02 | 1 | 0 | false |
| 新 CPU | off | 79/1 | 0.02 | 0 | 0 | false |

首接触 oracle 注入前相对角速度：旧 1.88248 rad/s，新 1.41126 rad/s。
新 on/off 首接触法向相对速度分别 -0.06645 / -0.06823 m/s，切向速度 0.02622 / 0.02493 m/s。
四组均保留真实 contact loss；新 on/off 的失接触向上相对运动样本为 5/6，旧组为 0/0。
所有组在有限 post-loss 窗口都没有达到 clearance>1 cm 的 separation 样本；
这些是额外诊断计数，不修改接触检测或成功定义。

新组 raw target 位置误差 0、最大姿态误差约 3.73e-9 rad、线速度差分误差 0、
角速度差分误差约 4.68e-8 rad/s，policy 边界实际 pose jump 为 0。
这支持首 episode 的运动驱动成立，**不意味着控制器已解决着陆，也不意味着 reset gate 通过**。
settle 仍只由原 policy-end `_get_dones` 更新；physics safe-contact 连续时长只加诊断记录。

## 交付与复现

全部命令：[commands.sh](../benchmarks/physics_rate_deck_contact_20261110/commands.sh)。
四组逐 physics CSV、JSON、比较表和原始日志位于
[证据目录](../benchmarks/physics_rate_deck_contact_20261110/comparison.csv)。
最终 reset 最小复现：[1-env](../benchmarks/physics_rate_deck_contact_20261110/integration_1env.json)、
[16-env](../benchmarks/physics_rate_deck_contact_20261110/integration_16env.json)。
Kit 可能在异常后仍返回 exit 0，必须读取 JSON 的 BLOCKED/error 和 runtime_error，不能只看退出码。

[修正运动视频，oracle off](../benchmarks/physics_rate_deck_contact_20261110/drone_new_oracle_off.mp4)
为实际 headless render，H.264 / 720×404 / 25 fps / 82 帧 / 3.28 s。
已完整解码并查看 1 s、接触附近 3.15 s 抽帧；没有声称人工完整审阅。
初版 405 奇数高度导致编码失败，记录保留于 logs，最终视频重新生成并通过 ffprobe/解码检查。

代码评审的 reset finding 通过 fail-fast 防护并诚实标为阻塞，没有把它改写为修复通过。
reward、controller、轨迹范围、摩擦、质量、惯量、成功阈值均未调。
未训练 PPO，未执行 S7 retry、S8、SITL，未合并、未推送。停止本轮，不自动开启控制器重设计。
