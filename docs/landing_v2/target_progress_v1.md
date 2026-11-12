# landing_v2 target_progress_v1 有界学习结果

2026-11-12。协议 `landing-v2-target-progress-20261111-01`。本轮完成归一化修复和一次连续 100-update 训练，但没有交付通过两个开发面板门槛的学得候选策略。全部学习产物继续标为 **exploratory / SIM_MODEL_ONLY**。

| 验收项 | 状态 | 证据边界 |
| --- | --- | --- |
| NORMALIZATION_CONTRACT | PASS | 100 次实际首 loss 前向检查误差均为0；全部101个 checkpoint 的 BC input RMS buffers 位级相同 |
| LEARNING_RUN | PASS / BUDGET_COMPLETE | 单启动，combined_warm，连续完整100次更新，无重启或 resume |
| CANDIDATE | FAIL | u001/u020/u100 的主面板均未通过；没有唯一合格者 |
| 扩展开发面板 | NOT_RUN | 无合格主面板候选，0 attempts，不转移剩余额度 |
| FINAL_METHOD | NOT_COMPLETE | 正式多 seed、合规教师数据、新盲测、真实 PX4 Route A 闭环及部署证据仍缺 |

## 源码、协议与版本边界

起点 `88004c9f079a866b8b45e22e9816d1214d83b974`，原分支 `fix/landing-v2-learning-stability`，工作区干净。按要求在原 checkout 建立 `feat/landing-v2-target-progress`；没有 git reset、stash、资产复制、合并或推送。

运行源码和必要测试先冻结于 **`f3012ba6c1a265ba69a3a34bb0edf4fd41b42db8`**，源码指纹 `f7fd9cd0dc9a200c80dfa5c7d88d0f4770bdc9db46cfd753c9fc13aee97a6d35`。全部训练与评价均使用该版本，评价 manifest 已逐一核对。配置见 [experiment_target_progress_v1.yaml](../../configs/landing_v2/experiment_target_progress_v1.yaml)，YAML 文件 SHA256 为 `84c17e46efdadc904ef58afedde46d8f03002da1ad08bff7e41ac88a46c2f49c`；协议内容指纹为 `fb7d2dda97457a2efd7d986133befb2dddcc140c1ea03a77ebdfd4ef0113ce4b`。

唯一一次收尾独立审查发现评价审计异常可能保留 `run_completed=True`。**试验后**提交 `2d53b4c` 显式清除此标志，并同步 bounded-protocol docstring；不改 PPO、物理、控制或评价数学。新用例在无 Kit 条件下观察到 RED，再得到 GREEN（1 passed，27 deselected）。实际三个面板均成功完成审计，该修复不影响已保存结果；未据此重跑任何物理。完整边界和审查结论见 [review.md](../../benchmarks/landing_v2/target_progress_v1/review.md)。报告以另外的文档提交保存，最终 HEAD 不等于运行源码。

本轮只新增冻结 input RMS 这一算法稳定性干预；训练 profile、上限和评价协议也按新协议登记。新训练是组合运动分布，旧 recovery 是静态恢复分布，**不是“只改 RMS”的因果 A/B**。39D、动作定义、连续 learned stage、奖励、共享 critic、可训练 state-independent sigma、stock PPO/GAE、控制器、估计器、物理、10秒期限与成功判据均未改变。没有 BC 辅助 loss。

## NORMALIZATION_CONTRACT

`LandingAgent.set_train()` 先调用 stock 实现，再仅将 `model.running_mean_std` 置为 eval。BC 加载后固定其全部 state_dict buffers 的 fingerprint，每次 update 前后、诊断和保存时检查。Input RMS count 始终为 **15764**；value RMS count 按 stock 从 **1 增至76801**，没有冻结 critic 或 sigma。

100 次更新的第一次实际优化前向均使用真实 minibatch 和 detached 输出核对，检查发生在 backward/Adam 之前。mu、sigma、neglogp、ratio 最大误差均为 **0**，严格满足 1e-6 / 1e-6 / 1e-5 / 1e-5 的固定容差。Hook 不替换 stock loss、梯度或优化函数。

BC SHA256 为 `4b5772f9fcb21a0b975927dab53bf4d3c4533119103096ded42cb13931cf22f7`。实际初始化模型/RMS 与 BC 完全相同、optimizer 为空，IdentityScheduler 正确实例化。原4930条 raw observations 的确定性输出最大差0，复现 **b=0.01749604381620884**。已有真实 rollout 的原 BC/原 RMS 前向 mu、sigma、neglogp、ratio 误差也全为0；只读已有数据，没有新增仿真或重跑旧归因矩阵。证据见 [preflight.json](../../benchmarks/landing_v2/target_progress_v1/preflight.json)。

BC 基线复用准入通过：观测/动作/控制/物理/状态源/evaluator 合同一致，任务、估计、执行、评价相关源码与旧 manifest 提交逐文件比对。10s、policy_dt=.04、250步合同保持。原基线 [episodes.csv](../../benchmarks/landing_v2/recovery_v1/episodes.csv) SHA256 为 `6065a0650b057620030eddcf867b48245ecec045a3bf49246b1388f76d284b16`，panel=bc 的32行完整且成功6次，成功键为：

- (approach_static, 2005)
- (moving_warm, 2005)、(moving_warm, 2006)
- (rotating_warm, 2005)、(rotating_warm, 2006)
- (combined_warm, 2003)

没有新增 BC 基线回合。旧 recovery 协议、配置、输出、账本保持原有历史语义且未重新打开。

## LEARNING_RUN

BC-init、training seed42、训练场景1000–1127，u1起全程 `combined_warm`。CPU physics / CPU learner，torch threads1，N16/H24/minibatch384/mini_epochs5，全部500个实际 Adam step 的 LR 都为1e-4，lr_schedule=null / IdentityScheduler。见 [resolved_fixed.yaml](../../benchmarks/landing_v2/target_progress_v1/resolved_fixed.yaml) 与 [commands.sh](../../benchmarks/landing_v2/target_progress_v1/commands.sh)。

完整100次更新均通过技术和 KL 检查，最高有效 update 为100，停止原因 `BUDGET_COMPLETE`。最大固定 rollout flight KL 为 **0.01266082749**，未触发 .03 warning 或 .10 hard stop；没有 TECHNICAL_STOP、LEARNING_GUARD_STOP 或 NO_PROGRESS。探针只用于 no_grad 诊断，未进入 PPO loss。

| Update | 固定参考 flight KL | BC mu-label MSE | MSE / b |
| --- | ---: | ---: | ---: |
| 1 | 0.01266082749 | 0.01752904989 | 1.001886 |
| 20 | 0.00677438872 | 0.02240244113 | 1.280429 |
| 100 | 0.00432671513 | 0.06859920919 | 3.920841 |

u44–u100 的 MSE 超过2b，仅为 warning；没有超过4b的 high_drift，未使用旧 MSE 硬停。逐 update 全部 mean/last、实际LR、KL、sigma、input/value RMS、4930条探针结果及首前向误差见 [updates.csv](../../benchmarks/landing_v2/target_progress_v1/updates.csv)，完整原始 JSONL 留在 ignored outputs。

训练自身产生210个自然完成回合：真实首次接触177、成功16、deadline35、premature157、fatal2。终止证据从 `env_step` 返回的 info 立即 deepcopy，按 env_id 排序；210个本地 episode ID 和 (policy_step,env_id) 键均唯一。自然64回合窗口未满足无接触/无成功条件。没有 external_cut；另外16个仍在进行的回合按 UNFINISHED 保存，未伪装为失败。训练成功数不等于确定性评价成功率。

`u000…u100` 共101个完整 checkpoint 已逐个加载核对：epoch/frame、全部 input RMS buffers、optimizer 步数及 model/RMS/optimizer/RNG/源码配置字段均正确；u000 全模型与原 BC 相同且 optimizer 为空。见 [checkpoint_audit.json](../../benchmarks/landing_v2/target_progress_v1/checkpoint_audit.json) 与 [checkpoints.jsonl](../../benchmarks/landing_v2/target_progress_v1/checkpoints.jsonl)。首个与最后完整 rollout 为 `outputs/landing_v2/target_progress_v1/fixed/rollout_u001.pth`、`rollout_u100.pth`，均保留原格式。大 checkpoint、完整 episode/trace/buffer 不入 Git，文件指纹见 [fingerprints.json](../../benchmarks/landing_v2/target_progress_v1/fingerprints.json)。

## CANDIDATE 与开发面板

训练进程退出、Kit关闭后，先冻结不可随结果修改的 [evaluation_plan.json](../../benchmarks/landing_v2/target_progress_v1/evaluation_plan.json)。候选严格为实际存在且技术/KL合格的 u001/u020/u100，未添加其他 update。面板均为 N1、sensor_emulated、deterministic、learned stage；按 static/moving/rotating/combined 顺序，各 seed2000–2007 八回合。它们都是开发回归 seed，不能称盲测。

| Checkpoint | 真实路径 | SHA256 | 主面板门槛 |
| --- | --- | --- | --- |
| u001 | `outputs/landing_v2/target_progress_v1/fixed/u001.pth` | `ad145dd790160e54db1a1627cf3e4363921c19513c125aa6b8532b3ace37fc95` | FAIL |
| u020 | `outputs/landing_v2/target_progress_v1/fixed/u020.pth` | `206ca0cf6d08149b8333da1be3e57db37e83a3db341983fa60948cf3219b54b6` | FAIL |
| u100 | `outputs/landing_v2/target_progress_v1/fixed/u100.pth` | `70b49575a114f195c39a48a167403da919c7e3cd3e9477be406c4c2d6dc7e56c` | FAIL |

主面板门槛保持：每个 profile≥4/8、premature≤8/32、fatal=0，且原 BC 六成功至少保留4个；唯一选择按预登记五项排序，没有人工挑模型。逐 profile 数据如下；Authority 指 authority_transferred_fraction>0，包含 recovery-abort 后撤权，不能据此声称实际安全卸载。末列依次为终止时 true support≥.12s、实际 unload≥.40s、安全零输出 retention≥1.00s 的回合数。

| Checkpoint | Profile | Success /8 | First contact | Authority | Deadline | Fatal | Premature | Return mean | Support / unload / retain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| u001 | approach_static | 0 | 3 | 3 | 6 | 0 | 2 | -9.509 | 1 / 0 / 0 |
| u001 | moving_warm | 2 | 3 | 3 | 5 | 0 | 1 | 14.407 | 2 / 2 / 2 |
| u001 | rotating_warm | 1 | 4 | 3 | 6 | 0 | 1 | 2.973 | 2 / 1 / 1 |
| u001 | combined_warm | 2 | 4 | 3 | 5 | 0 | 1 | 13.264 | 2 / 2 / 2 |
| u020 | approach_static | 6 | 8 | 8 | 0 | 0 | 2 | 50.983 | 6 / 6 / 6 |
| u020 | moving_warm | 4 | 8 | 8 | 1 | 0 | 3 | 27.727 | 5 / 4 / 4 |
| u020 | rotating_warm | 1 | 8 | 8 | 0 | 0 | 7 | -18.190 | 1 / 1 / 1 |
| u020 | combined_warm | 3 | 8 | 8 | 1 | 0 | 4 | 11.752 | 4 / 3 / 3 |
| u100 | approach_static | 0 | 8 | 8 | 0 | 0 | 8 | -30.012 | 0 / 0 / 0 |
| u100 | moving_warm | 0 | 8 | 8 | 0 | 0 | 8 | -30.508 | 0 / 0 / 0 |
| u100 | rotating_warm | 0 | 8 | 8 | 0 | 0 | 8 | -30.960 | 0 / 0 / 0 |
| u100 | combined_warm | 0 | 8 | 8 | 0 | 0 | 8 | -32.011 | 0 / 0 / 0 |

| Checkpoint | 总成功 /32 | BC新增 / 丢失 / 保留 | Premature /32 | Fatal | 门槛 |
| --- | ---: | --- | ---: | ---: | --- |
| u001 | 5 | 2 / 3 / 3 | 5 | 0 | FAIL：各profile及BC保留不足 |
| u020 | 14 | 10 / 2 / 4 | 16 | 0 | FAIL：旋转1/8、组合3/8，premature超限 |
| u100 | 0 | 0 / 6 / 0 | 32 | 0 | FAIL：各profile、BC保留和premature |

逐 profile、逐 seed 的96行完整比较见 [episodes.csv](../../benchmarks/landing_v2/target_progress_v1/episodes.csv)，包含 Success、真实 first contact、authority、deadline、fatal、提前接管、return、支持/卸载/保持、接触误差/速度/姿态及stage变化；各 checkpoint 对BC的新增、丢失和保留键也在 [summary.json](../../benchmarks/landing_v2/target_progress_v1/summary.json)。没有只报总成功率。

所有主面板均完整，未发生 INCOMPLETE。没有合格者，selection=null，扩展seed2008–2015面板为 **NOT_RUN**，没有改选或补测。3000–3063保持未使用。本轮没有通过两面板确认的策略，因此不交付“已验收候选”的 play 命令。

## 失败阶段与唯一优先下一项假设

从已有数据可定位：u001主要停在接近/下降（22个deadline）；u020全部32回合已触地，但16次提前撤权/接管，只有14次完成真实卸载与保持。另2个 deadline 是 moving/combined 的seed2002：分别到9.37s/9.36s才首次触地，10s到期时仅卸载.37s/.35s，尚未开始保持。未延长期限。

u100全部32回合已真实触地，但没有一例达到终止时连续真实安全支持.12s，也没有完成实际卸载或保持。按现有 Supervisor 分支和终止 recoveries 分解，**26/32为recoveries>3触发的abort/disposal撤权，6/32为估计支持计时后的handover**；evaluator仍原样把二者记录为premature_estimated_handover，没有改数学或重标成功。该分支解释来自已保存数据与源码，不是新增评价。

四个代表性轨迹窗口见 [handover_trace_cases.json](../../benchmarks/landing_v2/target_progress_v1/handover_trace_cases.json)，含真实/估计接触、safe、raw/applied reference、动作、实际stage、authority和物理sample_id：

- u020/rotating/2001：真实支持仅.10s，recoveries=1，已撤权；其动作z=-1、stage action=1，实际stage=1。
- u020/rotating/2002：recoveries=4，真实支持0，因abort撤权；实际stage约.537。
- u100/static/2000：recoveries=4，真实支持.01s；撤权时stage action=-1，实际stage约.535，不能把全部失败简化为“stage一直过高”。
- u100/moving/2004：recoveries=3但已估计计时接管，真实支持0；实际stage约.625。

**唯一优先下一项假设：估计接触的间歇丢失累计恢复次数，并在 learned 速度/stage 尚未形成连续真实安全支持时撤去控制权，是后期候选失败的主要瓶颈。** u100的26次recovery-limit撤权、其余6次支持计时不一致，以及u020有真实接触却大量提前接管，支持把这一协调问题作为下一独立方法检验的优先项；目前不是隔离因果结论。RMS位级稳定、首次ratio一致和小单更新KL不能保证行为稳定。本轮没有修stage、监督器或估计器，没有把失败归为笼统“训练不足”，没有自行扩训。

## 最终预算、验证与正式方法缺口

根权威账本 `outputs/landing_v2/target_progress_v1/budget.json` 已关闭为 COMPLETE / CANDIDATE_FAIL；Git中 [budget.json](../../benchmarks/landing_v2/target_progress_v1/budget.json) 是逐字镜像。

| 项目 | 实际消耗 | 上限 / 状态 |
| --- | ---: | --- |
| Teacher attempts / BC epochs | 0 / 0 | 0 / 0，PASS |
| 真实训练启动 | 1 | 1，PASS |
| Update attempts / 完整updates | 100 / 100 | 100，PASS |
| 训练预约 / 调用 / 返回 / 完整优化 transitions | 38400 / 38400 / 38400 / 38400 | 38400，PASS |
| Adam调用预约 / 实际完成 | 500 / 500 | 500，PASS |
| 新评价episode attempts / 完成 | 96 / 96 | 128，PASS |
| 评价预约transitions | 24000 | 32000，不退款/挪用 |
| 评价实际调用 / 返回transitions | 16589 / 16589 | 32000，PASS |
| 扩展面板 / seed43 / 3000–3063 | 未执行 / 未执行 / 未使用 | NOT_RUN / NOT_RUN / RESERVED |
| 不确定训练 / 评价消耗 | 0 / 0 | 无补跑 |

必要定向 RED/GREEN 和 stock 人工输入测试已保存；冻结前唯一一次 `tests/landing_v2` 整体回归为 **65 passed，18条上游弃用警告**。收尾修复只运行其定向无Kit RED/GREEN，没有第二次整体回归，也没有历史全库测试。source/config/data/rollout/trace/checkpoint 指纹、resolved参数、真实命令、全局账本、更新指标、候选清单、主面板和扩展NOT_RUN均在 [target_progress_v1](../../benchmarks/landing_v2/target_progress_v1/summary.json)。

FINAL_METHOD仍为 **NOT_COMPLETE**：原teacher采集超预算的历史事实未消除，当前BC和派生产物不能称合规正式数据；仅training seed42、开发seed2000–2007，尚无正式多seed统计、合规重新采集/BC、新盲测与公平对照/消融、估计/延迟/动力学迁移资格化。真实PX4 Route A闭环、受控部署及实机证据均未执行；未执行GPU物理/learner试验、视频、SITL或硬件运行。本分支只保留本轮代码与结果，不合并、不推送，预算关闭后停止。
