# CPU Reference Landing Loop v1 acceptance

2026-11-10，项目 `/home/wlsea1/quadcopter_waypoint`，分支 `feat/cpu-reference-landing-loop`。从实际 HEAD `732bdb5` 原地新建分支，没有 reset、stash、复制工程、合并或推送。已按实施计划执行 Task 1～7。交付状态是 **CPU 功能和有界训练管线通过；保留 mixed/学习策略失败及历史资产缺失，不声明全量 PASS**。

正式任务：`Isaac-Quadcopter-ShipLanding-Px4ReferenceLoop-Direct-v1`。唯一正式 run/eval 入口为 [`scripts/rl_games/run_reference_landing.py`](../scripts/rl_games/run_reference_landing.py)。旧诊断脚本和旧任务保持原用途，规则基线只读取公开 42D policy observation，经 `env.step(action)` 执行。

| 验收项 | 本轮实际结果 |
| --- | --- |
| 新版 CPU 运行/reset | 1/16-env 各 10 轮 full/subset reset；256 正常 step；成功、失败、超时自动 reset 全覆盖 |
| 部分 reset | `[15,1]`；其余 14 行机器人、甲板、时钟、目标、控制记忆和生命周期逐位一致；全局物理时间不推进 |
| reset 历史独立性 | 同 seed 的初始观测、首个实际参考一致；沿用已修复的 native reset，未重新寻找方案 |
| 样本与终端 | 每 policy 步 4 个完成物理样本；末子步补齐；重复 sample 不重复计时；reset 设置 episode 消费栅栏；自动 reset 前锁存终端快照 |
| rl_games wrapper | 真实 `RlGamesVecEnvWrapper.step` 验证 timeout 的 `time_outs=True`、物理失败的 `time_outs=False` |
| easy 固定功能用例 | static/translation/heave × 开发 seed145/146/147，共 **9/9 成功** |
| easy 16-env 批量 | 每种 profile **32/32 成功**，共 96 完成 episode；保留每行终端记录 |
| mixed 开发场景 | seed145 成功；146 卸载期间到达时间上限；147 时间上限前未接触。完整保留 **1 成功、2 超时** |
| PPO 更新往返 | seed42，16 CPU env，CPU learner，horizon24，minibatch384，64-64；恰好 **5+2** 次更新 |
| PPO checkpoint | 新进程固定观测动作最大误差 **0**；optimizer/model/RMS 恢复逐项 hash 一致；epoch/frame 为 0/0 → 5/1920 → 7/2688 |
| 学习策略着陆 | 5 次更新 checkpoint 的正式完整 episode **超时**；管线通过不表示学会着陆 |
| 全量 pytest | **268 passed，21 subtests passed，4 failed**；4 项均为历史资产缺失，代码失败 0；无 skip/ignore |
| 旧兼容性 | 旧 CPU 1/16-env reset integration、旧 16-env GPU smoke 均 PASS |
| 新版 GPU | **NOT QUALIFIED**；没有开发、调参或升级 GPU 修正路径 |

证据均在 [`benchmarks/cpu_reference_loop_v1/20261110/`](../benchmarks/cpu_reference_loop_v1/20261110/)：根 `summary.json` 分列结果，`episodes.csv` 汇总 108 个正式 baseline episode；各运行目录另含逐 episode CSV、原始终端记录、完整 policy/physics 轨迹和配置 manifest。`commands.sh` 保留可复制的正式命令与门控顺序；`*.log.gz` 为实际 stdout/stderr，失败启动、早期超时和测试失败日志也保留。重放必须指定新 `RUN_DIR` 和新 experiment prefix，正式 runner 拒绝覆盖已有 summary。

物理时间协议冻结为：100 Hz physics/controller、25 Hz policy；连续安全支持 **0.12 s** 后进入 UNLOADING，锁存此前实际施加的 thrust/moment，在 **0.40 s** 内以 smoothstep 卸载到零，再以零 wrench 连续安全保持 **1.00 s** 才成功。SUPPORT_CONFIRM 的不安全样本清零连续计时；UNLOADING 失接触、RETAIN 不安全或 fatal 接触明确失败。fatal 优先于同一子步的候选成功，历史支持事件不能掩盖后续失败。10 s 时间上限按完整物理时间触发 truncated；物理失败/完整成功为 terminated。终端记录含 reset 前 observation、robot state、deck pose/twist、实际 wrench、阶段、时间、原因与动作接管比例。

卸载只作用于新任务真实施加的 wrench，未改变质量、惯量、摩擦、碰撞、重力，也没有运行中写 robot pose/twist、角速度 oracle 或人为粘住甲板。参考选择在新任务内显式关闭旧终端 deck-normal blend；原低层增益和 reward 系数未调参，landing bonus 仅绑定完整新版 success。stochastic SeaState 与 corrected motion 的未支持组合明确拒绝。

观测版本为 `reference_loop_obs_v1:42`：前22维顺序保留，追加甲板系底部接触代理点误差/相对速度、上次实际滤波速度参考、世界系 wxyz 姿态参考、四阶段 one-hot、support/retention 秒数与卸载比例。动作仍为四维归一化相对速度与阶段动作。manifest/checkpoint 绑定 task、observation、action、physics、evaluator、control 版本及物理/控制配置。旧22维 checkpoint 和 RMS 不允许加载。

独立代码审查发现初始配置指纹漏了接触阈值、终端姿态限制和部分 fatal 边界。8 个参数变更拒绝测试先全部复现失败，补齐后通过。最终 loader 从 checkpoint **已保存的完整 env_config** 重算当前指纹，不依赖早期记录较窄的 digest；原 checkpoint 文件未改写。`checkpoint_load_final/checkpoint_load.json` 记录当前重算 hash 和零动作误差；`restore_only_current_checker/result.json` 使用真实 agent 重新恢复 optimizer/model/RMS/epoch/frame，**未执行更新**。这项兼容检查修复没有扩大 PPO 预算。旧源码位置测试同步改为直接执行真实注入的 scratch 保存 factory，并验证 resume 拒绝；历史资产测试未修改。

训练记录 `ppo_initial/updates.jsonl` 和 `ppo_resume/updates.jsonl` 保存每次真实 rollout 形状、reward、actor/value head 参数变化、loss、advantage、value、pre-clipping gradient norm、KL、entropy、clip fraction。使用原 rl_games PPO，仅加诊断 hook 和版本化保存/恢复，没有复制或重写 PPO。checkpoint 包含精确初始状态、模型/RMS、Adam 状态、epoch/frame、Python/NumPy/Torch RNG 和 scheduler 状态。恢复的是优化器/训练状态，**不是整个仿真轨迹的位级续接**。训练窗口内没有完成 episode，所以 rl_games 最终文件名中 `rew_-inf` 表示尚无 episode reward；实测 minibatch reward/loss/gradient 全部有限，不把该文件名当作数值发散或着陆成功。

实际环境：Python **3.11.15**，Isaac Sim **5.1.0.0**，Isaac Lab **2.3.2**（commit `37ddf626871758333d6ed89cf64ad702aef127d0`），Torch **2.11.0+cu128**，隔离 rl_games **1.6.1**。驱动 **580.178.04**，RTX5090 D v2。依赖层为项目 `.deps/physics-rate/site-packages`，没有升级共享 active-adaptation venv 或修改共享 Lab/Sim 源码。渲染启动曾被外部 VS Code 生成器留下的 SDK 空 namespace marker 遮蔽；最终仅在进程内过滤 Kit import cache 中的精确生成器占位项，真实模块不变。格式化工具 black25.1.0 使用独立 uv tool cache。

直接运行：

```bash
cd /home/wlsea1/quadcopter_waypoint
export TASK_PY=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
export PYTHONPATH="$PWD/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint"
export PYTHONNOUSERSITE=1
"$TASK_PY" scripts/rl_games/run_reference_landing.py --headless --device cpu \
  --profile static_easy --policy baseline --num_envs 1 --episodes 1 --seed 145 \
  --video --output-dir logs/reference_landing_new_run
```

实际训练/加载/恢复命令完整保存在 [commands.sh](../benchmarks/cpu_reference_loop_v1/20261110/commands.sh)，其中环境 `--device cpu` 与 `agent.params.config.device=cpu`、`device_name=cpu` 分别指定。`--max_iterations 7 --checkpoint ...ep5...` 只执行 epoch6/7，不是另外7次更新。正式 eval 的 checkpoint 模式同样只通过公开 observation/action 运行；学习策略超时时 runner 返回失败，独立 `checkpoint_load.json` 记录推理往返是否通过，两个结果不混用。

完整视频（文件名标明 policy、CPU、oracle=false、版本）：

- [static_easy seed145 成功](../benchmarks/cpu_reference_loop_v1/20261110/static_video_final/baseline_cpu_oracle-false_reference-loop-v1.mp4)：4.44 s / 111 帧，包含卸载和完整保持；物理成功事件4.38 s。
- [mixed seed145 成功](../benchmarks/cpu_reference_loop_v1/20261110/mixed_video_final_145/baseline_cpu_oracle-false_reference-loop-v1.mp4)。
- [mixed seed146 失败](../benchmarks/cpu_reference_loop_v1/20261110/mixed_video_final_146/baseline_cpu_oracle-false_reference-loop-v1.mp4)：首次支持9.88 s，时间预算内未完成卸载/保持。
- [mixed seed147 失败](../benchmarks/cpu_reference_loop_v1/20261110/mixed_video_final_147/baseline_cpu_oracle-false_reference-loop-v1.mp4)：10 s 内未接触。
- [PPO checkpoint 超时](../benchmarks/cpu_reference_loop_v1/20261110/checkpoint_video_final/checkpoint_cpu_oracle-false_reference-loop-v1.mp4)。

五个最终视频均用 ffprobe 检查并完整解码；首帧非黑帧。RGB预热仅调用公开 render，不推进物理；定向重录确认物理结果和事件时间与原视频完全一致，原稿保留。未声明人工完整观看全部视频；关键帧视觉检查与编码检查分开记录在 `video_checks.json`。渲染使用 GPU 不代表 PhysX dynamics 已切换到 GPU。

四个历史原件仍缺失，已有旧主机连接 `DevSpace_J_WLSEA.open_workspace` 返回 MCP `-32603 Internal error`，未猜地址、开放服务或生成替代文件。预期 SHA-256 继续使用 `benchmarks/native_reset_fix_20261110/original_assets.sha256`，本轮 `manifest.json` 逐项记录 actual=null：

- `logs/imitation/behavior_cloning/bc_init_rlgames.pth`
- `logs/imitation/behavior_cloning/best_bc.pth`
- `logs/imitation/expert_dataset/manifest.json`
- `logs/imitation/actor_preserving_ppo/bc_init_separate_formal_lambda50.pth`

全量保留的失败为 `test_actor_preserving_checkpoint_migration.py` 中：`test_shared_to_separate_migration_preserves_actor_rms_and_parity`、`test_frozen_actor_preserving_checkpoint_metadata_remains_readable`、`test_migration_is_deterministic_for_critic_seed`、`test_migration_refuses_overwrite_and_invalid_source`。`final_tests_delivery.xml.gz` 与压缩日志是本轮实测结果，不使用历史报告替代。

阶段提交依次为 `2cbc66d`（计划/现场基线）、`440ca24`（launcher/SeaState guard）、`5338d73`（物理时间评价）、`f699309`（新版任务）、`cb27742`（公开基线/runner/矩阵）、`09246ca`（有界 PPO 往返）；末次交付提交包含审查修复、最终回归、README 与本报告。中途外部产生的文档提交 `a427ca3` 已完整保留，未覆盖其 README/编辑器/环境文档内容。

工程判断仅有两项：近接触 baseline 从几乎悬停的 -0.08 改为已有动作包络内 -0.30 m/s，以形成可测支持载荷，物理与验收阈值不变且重跑9个easy用例；针对外部生成的 SDK namespace 占位项采用进程内兼容处理，并用真实视频验证。未追加自动复飞、GPU研发、S7/S8、SITL、长训、超参数搜索或模型驱动研究范围。

新版配置默认 device=cpu，并以行为测试验证不改变 legacy 默认；所有正式运行仍显式指定环境与learner设备。最终新增模块函数/类 docstring 扫描无缺失，git diff --check 通过。
