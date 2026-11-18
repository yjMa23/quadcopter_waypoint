# landing-v2 reset 首帧一致性与冻结 u020 名义回归

2026-11-18（香港时间），资格范围为 **SIM_MODEL_ONLY**。

| 门槛 | 结果 |
| --- | --- |
| `reset_consistency` | **PASS** |
| `nominal_regression` | **PASS，64/64** |

旧 `envelope_v1` 的 256/256 名义结果和 `SCENE_VALIDATION_BLOCKED` 结论仍适用于其执行版本。八格扩展筛查状态均为 `NOT_RUN`。 [原始报告](envelope_v1.md)

## 根因与修复

实际运行的 IsaacLab 为 `37ddf626`（v2.3.2）。`write_root_velocity_to_sim` 将速度写入 PhysX 和质心缓存。`_sensor_packet` 随后经 `read_body_state` 读取世界系根链接速度，根链接缓存仍处于同一个 SDK 时间戳，因而可能带入上一回合的速度。

`_reset_idx` 改用公开 `write_root_link_velocity_to_sim(state[:, 7:], ids)`。该接口同步指定行的根链接缓存，再将速度换算到质心并写入 PhysX。此处写入的三维线速度和三维角速度均为零，换算后仍为零。物理执行版本为 `d163712`。 [复位源码](../../source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env.py#L579)

## 实际 IsaacLab 首帧探针

固定 `combined_warm`、各行目标 seed 和初始状态，以公开状态写入准备两种不同的线速度和角速度历史并读取缓存。探针截取实际复位 sensor packet，并将公开 reset 或自动复位的 step 返回值直接送入冻结 u020。干净基线为新环境的首次完整 reset。所有 39D 观测和四维动作均有限，原生初始速度误差为零，初始位姿最大误差为 `3.58e-7`。 [登记与容差](../../benchmarks/landing_v2/reset_consistency_v1/manifest.json)

| 路径 | 旧版缓存最大绝对分量（m/s 或 rad/s） | 旧版跨历史观测 / 动作最大差 | 修复后缓存 / 跨历史观测 / 跨历史动作最大差 |
| --- | ---: | ---: | ---: |
| 1 环境完整 reset | 0.700000 | 1.299891 / 1.177513 | 0 / 0 / 0 |
| 16 环境完整 reset | 1.028125 | 1.955829 / 1.368409 | 0 / 0 / 0 |
| 16 环境非连续 indexed reset | 0.962500 | 1.820933 / 1.193785 | 0 / 0 / 0 |
| 正常 step 内自动 indexed reset | 0.918551 | 1.632371 / 1.189730 | 0 / 0 / 0 |

修复后各路的复位首包线速度和角速度均为零，与干净基线的 39D 观测和四维动作差均为零。手动 indexed reset 实际传入顺序为 `[12, 3, 7]`，自动复位通过公开外部截断请求在正常 step 内触发，SDK 顺序为 `[3, 7, 12]`。每次复位对其余 13 行的原生位姿和速度、关节、控制记忆、计时器与回合进度最大绝对差为零。手动检查覆盖整个公开 reset 及原有 forward，自动检查覆盖正常 step 内的复位边界。复位的 SDK 时间和物理计数器增量均为零，自动复位所在 step 解算原有四个物理子步。 [修复前包与动作](../../benchmarks/landing_v2/reset_consistency_v1/before.json) · [修复后包与动作](../../benchmarks/landing_v2/reset_consistency_v1/after.json)

seed 4100 的原 profile 与 5 秒居中 profile 保留约 `[+0.557045, −0.590699] m` 的甲板世界平移。沿用原甲板系变换后，足点相对位置最大差为 `2.24e-8 m`，相对速度差为零，39D 观测最大差为 `2.24e-8`，首动作最大差为 `5.96e-8`。固定 CPU 观测探针输出逐分量一致，checkpoint、模型和输入归一化统计的 SHA-256 与上轮记录一致。 [物理汇总](../../benchmarks/landing_v2/reset_consistency_v1/summary.json)

## 有限名义回归

每个 profile 运行原 seeds 3000–3007 和预先登记的 8 个新 seeds。审计覆盖 1,642 个历史文件，新种子为 52100–52131，按 profile 顺序分配。每组沿用原 `runner.evaluate`、严格冻结策略加载器、100 Hz CPU 物理与 10 秒期限。P95 为完成时间的线性分位数，余量为 10 秒减最慢完成时间。

| Profile | 原 seeds | 新 seeds | 失败 | 完成时间 P95（s） | 最小余量（s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `approach_static` | 8/8 | 8/8 | 0 | 9.1175 | 0.620 |
| `moving_warm` | 8/8 | 8/8 | 0 | 8.785 | 0.420 |
| `rotating_warm` | 8/8 | 8/8 | 0 | 8.2475 | 1.580 |
| `combined_warm` | 8/8 | 8/8 | 0 | 8.925 | 0.490 |
| 合计 | 32/32 | 32/32 | 0 | 8.985 | 0.420 |

64/64 成功均保留并逐回合核验原 0.12 s 真实支撑、0.40 s 卸载及连续 1.00 s 的零力、零力矩保持。fatal、premature、非成功 control_abort、技术异常和重试均为 0。失败阶段为空。 [逐回合结果](../../benchmarks/landing_v2/reset_consistency_v1/episodes.json) · [成功物理样本](../../benchmarks/landing_v2/reset_consistency_v1/success_chain.jsonl.gz)

## 消耗与执行记录

| 项目 | 实际 transitions | 预算 | reset 调用 / 受影响行 |
| --- | ---: | --- | ---: |
| 旧版及修复版诊断 | 128 | 1,024 transitions | 32 / 232 |
| 名义回归 | 10,939 | 64 次尝试，每次最多 250 步 | 72 / 72 |
| 合计 | 11,067 | 17,024 transitions | 104 / 304 |

上限在执行前由原期限和 0.04 s 策略周期解析为 `1,024 + 64 × 250 = 17,024`。按实际环境数计费，共有 44,268 个已解算环境行物理间隔。70 次自动 reset 的解算计入所在 step，复位另外按调用与行数记录。各进程的首次任务调用前 SDK 初始化时间读数均为 0.02 s，账本逐进程保留该读数。PPO、teacher、BC 与扩展筛查消耗均为 0，原预算散列及修改时间已复核。 [账本](../../benchmarks/landing_v2/reset_consistency_v1/ledger.jsonl.gz)

定向测试为 **50 通过**，与上表实际物理验证分别记录。基线全目录探测已有 9 个失败，包括隔离工作树缺少忽略的训练 checkpoint，以及旧评测 mock 缺少 `envelope_v1` 参数。 [命令与日志位置](../../benchmarks/landing_v2/reset_consistency_v1/commands.md)

唯一下一步是在新的独立任务中，基于修复提交重新登记原八格扩展筛查。
