# landing_v2 早期学习恢复试验

2026-11-11。协议 `landing-v2-recovery-20261111-01`；分支 `fix/landing-v2-learning-stability`，原始起点 `5db6c3bc5c342b77ad819589a7812069440e5ce8`。**本轮有界执行完成，两臂均未通过预先冻结的 rollout KL 保持门槛；没有验收 update20 或最终移动甲板着陆方法。**

运行源码先提交后冻结为 `a62789983f57258f0563f53724a44ce695776fe2`，源码指纹 `48865e757800d940dc8a289154fdca92b08bae64bf8d9e9904a9e1776a8c508f`。结果文档提交的 HEAD 不代表进程启动源码。收尾时仅另修复了异常中断记录的 `INCOMPLETE` 标签（提交 `f5a29e1b1d1734ec1cc924cbeca51c2e47e5b81c`），该补丁有定向 RED/GREEN；另将合成 PPO 测试输入改为纯人工观测，未启动任何新的真实试验。结束时独立审查记录见 [review.md](../../benchmarks/landing_v2/recovery_v1/review.md)。

## 协议与准入

[冻结 YAML](../../configs/landing_v2/experiment_recovery_v1.yaml) 已先单独提交于 `99426b0`。A 使用 adaptive + legacy，B 使用 `lr_schedule: null`；两臂学习率初值均为 `1e-4`。N16/H24/minibatch384/mini_epochs5、seed42、CPU physics/learner、torch threads1、BC 初始化及空 PPO optimizer 相同；训练 profile 全程 `approach_static`，配置场景池 1000–1127。未使用 3000–3063。

BC 文件 `outputs/landing_v2/bc/best_bc.pth` 的 SHA256 为 `4b5772f9fcb21a0b975927dab53bf4d3c4533119103096ded42cb13931cf22f7`，与冻结值相同。两臂在无物理准入以及实际 Agent 初始化时，model/RMS 与 BC 逐位一致、optimizer state 为空。原 teacher validation 成功 episode 的原 flight mask 保留 4930 条 39D raw observations，确定性 μ 输出最大差均为 0；复现 **b = 0.01749604381620884**。

[Resolved configs 与 diff](../../benchmarks/landing_v2/recovery_v1/resolved_diff.json) 只有 `lr_schedule` 和运行路径不同。`IdentityScheduler` 在当前安装版本确实实例化，B 的全部 5 次实际 Adam step LR 都为 `1e-4`。两臂 `u000` 的 model、optimizer、Python/NumPy/Torch RNG 完全一致；首个真实 rollout 的 observations/actions/μ/σ/value/reward/return/done 和 stock prepared dataset 逐元素相同，见 [初始化与 rollout 比对](../../benchmarks/landing_v2/recovery_v1/same_initialization_and_rollout.json)。这项比较没有新物理交互或新优化。

真实环境解析确认 `episode_length_s=10.0`、`policy_dt=0.04`、`max_episode_steps=250`。BC 的四场景各8回合基准完整且成功6次，准入通过。三个面板均为 N1、sensor_emulated、deterministic、learned stage，按静态/移动/旋转/组合顺序各使用 seed2000–2007。

## 已修复

- `--experiment` 接入实际 Runner 参数、课程、更新上限、每更新保存、暂停条件和预算；恢复协议的 `--arm` 在 Kit 启动前拒绝 all、500 updates、resume、错误 seed、设备与 output 路径。原 pilot YAML 未改写，默认课程与周期验证保留。
- 更新指标取 stock `super().train_epoch()` 的全部结果，独立保留 `mean` 与 `last`；记录每个实际 optimizer step 的 LR 及整次 min/max/last。没有把 clip 阈值伪装成 clip fraction。
- `prepare_dataset` 前克隆真实 raw observations、原 μ/σ 和公开 supervisor 前两种控制状态的 flight mask；优化后计算 pre-clamp `KL(old||new)`，不修改 stock 滚动 μ/σ、PPO loss 或 GAE。空 flight 返回 `N/A` 与0样本。
- 固定 BC 探针只做诊断：未裁剪 μ-label MSE、相对 BC 的裁剪动作逐维 MAE、sigma、input/value RMS 与数据量。诊断 no_grad，恢复所有参数/RMS、每个子模块 mode 与 Python/NumPy/Torch RNG。checkpoint 原探针仅恢复顶层 mode 的副作用已修复。
- 单一根目录 `outputs/landing_v2/recovery_v1/budget.json` 使用串行文件锁、原子替换与 fsync。启动前消耗启动额度；rollout 前预约384 transitions，逐 env.step 分别计调用及返回的16条实际交互；独立计完整优化 transitions 与 Adam steps。失败预约不退款。
- N1 评价在每个 episode 第一步前预约 episode 及最多250步；每一步再次准入，done/自动 reset 不授予下一 episode 的 step 权限，中断尝试不补抽。
- `u000`、每次完整更新的独立 checkpoint、索引、optimizer/RMS/RNG、真实完成计数、frame、启动源码/配置指纹均已保存。保存真实 stock buffer、返回的 rollout batch、stock prepared dataset；stock 原始未归一化 advantage 未公开，明确列为缺失，没有重算冒充。

## 更新与停止证据

两个臂的最后完整更新数均为1，因此 **U = min(UA, UB) = 1**。首个 rollout 也就是本轮最后一个完整 rollout。

| 指标（update1） | A adaptive | B fixed |
| --- | ---: | ---: |
| BC μ-label MSE | 0.0188450944 | 0.0188394003 |
| MSE / b | 1.0771 | 1.0768 |
| 固定参考 KL：全样本 / flight | 0.188333914 / 0.188333914 | 0.190791145 / 0.190791145 |
| 全样本 / flight 数量 | 384 / 384 | 384 / 384 |
| stock KL mean / last | 0.041524969 / 0.001442505 | 0.041425638 / 0.000528548 |
| actor loss mean / last | 0.042081613 / 0.032086153 | 0.041546572 / 0.032563921 |
| critic loss mean / last | 1.227425218 / 1.216279626 | 1.226951838 / 1.217144370 |
| 实际 step LR min / max / last | 0.000066667 / 0.000225 / 0.000225 | 0.0001 / 0.0001 / 0.0001 |
| 状态 | LEARNING_GUARD_STOP | LEARNING_GUARD_STOP |

A 的5次实际 LR 顺序为 `[0.0001, 0.0000666667, 0.0001, 0.00015, 0.000225]`，B 为5次 `0.0001`。两臂 MSE 均未触发 `2b/4b`，但 flight KL 同时超过 warning .03 和 stop .10；完整 update 保存后停止。门槛未修改。未发生 `TECHNICAL_STOP`，未运行 u002–u020。

裁剪 action 相对 BC 的逐维 MAE：A `[0.008242, 0.006955, 0.019897, 0.032602]`；B `[0.006984, 0.005383, 0.020323, 0.033067]`。两臂 input RMS count 从15764到16148，value RMS count 从1到769；对应摘要与 sigma 见每臂的 [更新日志](../../benchmarks/landing_v2/recovery_v1/summary.json)。这些共同变化只是观测事实，没有执行 RMS 冻结或 critic 预热。

## 同一 U 的闭环结果

下表所有行均为8回合。First contact 指任意真实首次接触；Authority 指 episode 曾转移控制权；Fatal 只统计 evaluator 的 `reason=fatal`，不把过早接管等其他失败混入。Return 为未缩放 episode return 均值。除 deadline 外的失败全部为 `premature_estimated_handover`，末列给其数量；逐回合实际终止 reason 保留在 CSV。

| 面板 | 场景 | Success | First contact | Authority | Fatal | Deadline | Return | 过早接管 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BC | approach_static | 1 | 4 | 4 | 0 | 5 | 0.939 | 2 |
| BC | moving_warm | 2 | 4 | 4 | 0 | 4 | 10.422 | 2 |
| BC | rotating_warm | 2 | 4 | 4 | 0 | 4 | 9.616 | 2 |
| BC | combined_warm | 1 | 5 | 5 | 0 | 4 | -4.228 | 3 |
| A@1 | approach_static | 3 | 5 | 5 | 0 | 3 | 21.800 | 2 |
| A@1 | moving_warm | 3 | 5 | 5 | 0 | 4 | 25.369 | 1 |
| A@1 | rotating_warm | 3 | 7 | 7 | 0 | 2 | 14.608 | 3 |
| A@1 | combined_warm | 2 | 7 | 7 | 0 | 3 | 6.225 | 3 |
| B@1 | approach_static | 1 | 7 | 6 | 0 | 2 | -8.906 | 5 |
| B@1 | moving_warm | 2 | 5 | 5 | 0 | 4 | 11.577 | 2 |
| B@1 | rotating_warm | 2 | 7 | 6 | 0 | 3 | 6.054 | 3 |
| B@1 | combined_warm | 3 | 7 | 7 | 0 | 1 | 12.237 | 4 |
| BC total /32 | 四场景 | 6 | 17 | 17 | 0 | 17 | 4.187 | 9 |
| A@1 total /32 | 四场景 | 11 | 24 | 24 | 0 | 12 | 17.001 | 9 |
| B@1 total /32 | 四场景 | 8 | 26 | 24 | 0 | 10 | 5.241 | 14 |

[episodes.csv](../../benchmarks/landing_v2/recovery_v1/episodes.csv) 包含96行完整面板记录，以及每个相同 profile/seed 对 BC 的 Success、First contact、Authority、Fatal、Deadline、Return 变化。[summary.json](../../benchmarks/landing_v2/recovery_v1/summary.json) 同时给出场景聚合、优化指标与状态。完整原始 episodes、manifest 与压缩 trace 在 ignored outputs，没有补跑或选择额外 checkpoint。

## 实际消耗与验收状态

| 资源或检查 | 实际值 | 冻结上限 / 结果 |
| --- | ---: | --- |
| Teacher attempts / BC epochs | 0 / 0 | 0 / 0，PASS |
| 真实 PPO 启动 | 2（每臂1） | 2，PASS |
| 训练预约 / 实际 / 完整优化 transitions | 768 / 768 / 768 | 15360，PASS |
| 更新尝试 / 完整更新 | 2 / 2 | 40，PASS |
| optimizer steps | 10（每臂5） | 独立计数 |
| 新评价 episode attempts / 完成 | 96 / 96 | 96，PASS |
| 评价预约 transitions | 24000 | 24000，余量不退款 |
| 评价调用 / 返回实际 transitions | 19689 / 19689 | 24000，PASS；不确定交互0 |
| BC hash / 初始化 / resolved diff / 期限 | 全部通过 | PASS |
| 必要 RED/GREEN | 已保留失败与通过日志 | PASS |
| tests/landing_v2 唯一整体回归 | 57 passed，16条上游弃用警告 | PASS |
| 收尾状态标签补丁及人工输入测试定向回归 | test_training.py：20 passed，16条上游弃用警告 | PASS |
| 两臂 KL 保持 | 均 > .10 | FAIL，按协议停止 |
| 共同更新闭环面板 | U=1，三个面板完整 | PASS（完成评价，不等于方法成功） |
| update20 / 第二训练 seed / 第三条件 | 未执行 | NOT_RUN |
| 历史全库 / PX4 / GPU / 视频 | 未执行 | NOT_RUN |

根账本已在三个面板完整核对后关闭为 `COMPLETE`，结果标记 `BOTH_LEARNING_GUARD_STOP`，预约与实际计数均保留。根账本见 [budget.json](../../benchmarks/landing_v2/recovery_v1/budget.json)，运行期间权威原件在 `outputs/landing_v2/recovery_v1/budget.json`。训练剩余预约额度没有使用；两臂启动额度已耗尽，不得据此继续训练。逐 update、LR、checkpoint hash/index 和实际执行 argv 均在 [recovery_v1](../../benchmarks/landing_v2/recovery_v1/commands.sh)；大 checkpoint 与原始 buffer 留在 ignored outputs。

测试阶段有一项偏差：早期合成 PPO 单元测试曾重复使用验证观测作为其人工环境输入，因此这些样本曾进入临时测试模型的 PPO loss。收尾自检后已改为纯人工零观测加公开 flight 状态，并重新运行 `test_training.py`（20 passed）。这些临时模型及其 optimizer 从未用于真实两臂，原 BC hash、实际初始化和首个真实 rollout 的逐位一致证据均保留；实际恢复训练从原 BC 重新开始，4930条验证样本在真实两臂中只做诊断。这是测试夹具的已纠正偏差，不隐去早期测试记录。

## 未解决、结论范围与唯一下一项假设

固定 `1e-4` **不足以满足本轮首个真实 rollout 的 KL 保持门槛**；共同 U=1 时，fixed 的 flight KL 略大，闭环成功8/32也低于 adaptive 的11/32，因而本轮不支持“fixed 更能保持行为/闭环”。两臂 μ-label MSE 均略增，而闭环总成功数都高于 BC；模仿误差、rollout 分布漂移与任务表现应分别解释，不能把探针 MSE 当最终 RL 目标。

本轮因工程门槛在 update1 停止，没有回答 update20 的行为或闭环稳定性，也没有重现或排除历史20步崩溃。当前源码与历史源码不同，不能认定调度为历史唯一根因。没有改变共享网络、critic 初始化、RMS 更新、sigma、stage、奖励、控制器、物理或监督器，不能自动把共同 KL 偏移归罪于 RMS 或 critic。

**唯一优先的下一项假设：首轮输入 RMS 统计更新是否对共同的 rollout KL 偏移有主要贡献。** 两臂相同输入/RMS变化与相近大 KL 仅支持优先检查这一机制，尚无隔离因果证据。本轮未进行 RMS 冻结、状态替换探针或任何第三条件；验证该假设需要另行明确授权的独立预算。

原 teacher 实际尝试数超预算的历史问题未被修复成“合规数据”。本轮继续使用该 BC，所有结果仅为 exploratory 恢复试验；seed2000–2007 是开发回归集，不是新盲测集。真实移动/旋转方法、可靠 learned stage 和更长学习稳定性仍未完成。
