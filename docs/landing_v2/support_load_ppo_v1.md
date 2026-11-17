# support_load_ppo_v1：候选晋级（GO）

2026-11-17。一次 seed42 CPU PPO 微调完成；唯一选定 **u020**。开发面板从 **27/32 → 32/32**，原27个成功和旧BC六例全部保留，原五条 deadline 全部解决。新种子确认 parent/candidate 均 **32/32**，逐seed新增0、丢失0、保留32；各profile均8/8，满足预登记晋级规则。全部评价 fatal、premature、非成功control_abort 均0。资格限于本轮 **SIM_MODEL_ONLY** 面板。

| 面板 | 静态/移动/旋转/组合成功 | 总成功 | 全32例平均T（秒） | 结果 |
| --- | --- | ---: | ---: | --- |
| 冻结parent，2000–2007，复用 | 8/7/6/6 | 27/32 | 7.876875 | 本轮学习基线 |
| 新u010，2000–2007 | 8/7/8/7 | 30/32 | 7.587500 | 开发合格，原27保留、解决3/5 |
| 新u020，2000–2007 | 8/8/8/8 | 32/32 | 7.398125 | 开发合格，原27保留、解决5/5；唯一选定 |
| u000 parent，2008–2015 | 8/8/8/8 | 32/32 | 7.890000 | 新种子冻结参照 |
| 已锁定u020，2008–2015 | 8/8/8/8 | 32/32 | 7.149688 | 确认不退化，GO |

T为真实成功完成时间，失败取10秒；始终对全部32例取均值。u020开发T降低0.478750秒，新种子T降低0.740313秒；选择先比较成功数，再比较全32例T，再比较update，未用成功子集均值筛模型。

唯一训练启动完成20/20 updates、20,480实际训练transitions、100/100 Adam尝试/返回；评价128/128 attempts、32,000预留、24,068实际transitions。总预留 **52,480**，总实际 **44,548**，账本 **COMPLETE**。额外物理smoke/debug、中断、重试、退款均0。u010仅保存，训练连续至u020后关闭Kit，再独立评价。

实现、验证、唯一训练、两个开发面板、锁定候选后的唯一确认配对及封账均完成。未重跑旧32例；未使用3000–3063；未开始额外PPO/teacher/BC/GPU/SITL/硬件；分支保留，未合并、未推送。

**唯一最优先的剩余问题：候选在未触碰的3000–3063保留场景上的独立泛化仍未验收。** 本轮到此停止。本轮只能评价整个微调方案，不能独立归因H64或奖励事件修正的贡献。

## 冻结与初始化证据

起点分支`feat/landing-v2-support-load`、实际HEAD`cc457f5b7ee5a35cb0d780d908165a484082dc2c`，工作区干净；在指定目录创建`feat/landing-v2-support-load-ppo`。没有覆盖用户改动。实际全部物理执行HEAD为 **`cee421c9239d52aa57bd0a0e8927acfce95af3d0`**，与原机制冻结`e1c5f8b7a0b66c6e676920290acd986d33fe77c8`区分。后续提交仅交付文档、执行命令和结果。

| 指纹 | SHA256 |
| --- | --- |
| 执行source | `224e17056adb8fb59ccaca31d0f2add23efb39c33bfd5c87e3d5b39bc058a760` |
| 新protocol语义 | `707e5016cec989867c0dbd3c5d8d5e9783aa67b93bea5bd6f4f8ba97c5691d4b` |
| 新YAML文件 | `849de25c28ccb85b2c38ab9d93681006badf3e9356e5ef790836ad170d97f5d8` |
| 原parent u020 | `206ca0cf6d08149b8333da1be3e57db37e83a3db341983fa60948cf3219b54b6` |
| 本轮u000 | `849ddc8b02955007ac4fac8325b138fbea703ea6ccc05eac543e322aaf89ad9e` |
| 本轮u010 | `1b8cf84dccc4abceb290e9f27f2f18a8076689ed00252f66632ae438708b7ea8` |
| 本轮u020，唯一候选 | `1dc03e8b91227b6ab3c5fe60fbe347363e39e8be18b053c881f815bcd8d34b56` |
| 全程input RMS | `70cb20353f6f6d7762c0eda140ca14e027a83a20aa7cec73331f2ff4f3c7a1d7` |

显式`--variant ppo_warm_start --ppo-warm-start`入口按parent文件哈希验证原合同并记录旧control v2→`route-a-support-load-v3`、旧未标记奖励事件→新事件合同迁移；没有借用evaluation-only豁免或放松全局strict resume。完整复制shared trunk、mu、sigma、value head、input RMS、value RMS。保存的u000全部model/RMS tensor与parent位级相同；5,270条归档actor有控制权的原始39D probe上mu最大误差0、sigma完全相同。probe指纹`924b646ecc0f6a8b4c750dea31309611a81fb0eaa65c6cb7ae82eea693d5a9c2`，只用于诊断，不进入loss。

新Adam为空，IdentityScheduler，Python/NumPy/Torch重新seed42，epoch/frame/update从0开始；未恢复旧optimizer、RNG或环境状态。只冻结input RMS，critic/value RMS/sigma照stock学习；value head与value RMS始终配对，未清零、未warm-up。原critic起初尚未适应新的事件回报。

## 实现与定向验证

新增一次性终止解析：锁存fatal > 其他evaluator物理失败/control_abort > 合法success > 未成功deadline。policy步末统一结算，日志、奖励和bootstrap使用同一结果。abort和deadline各至多一次−30；边界success不罚deadline；abort与raw success同拍不发+80；external cut仍为truncation并使用terminal-next bootstrap；局部reset清理对应行锁存。

**奖励事件已改变。** 新版本`terminal-failure-abort-deadline-v1`及hash `d3e1ad468d049d0f75adc25c08f03dc14160d53749f2a176c48cf2cff718ad5b`进入checkpoint，strict resume检查两者。dense计算和所有系数保持原值，系数hash仍为`cf1dd53e615edcbd0d72188a75e7c63a7e643b5806fa5c078a15d31dc9ff64a5`。旧开发parent平均return原记录65.320684，按新事件语义离线加入五次−30后60.633184；新u010/u020分别70.975228/78.140814。确认parent/candidate在同一新事件合同下实测77.221649/77.940431，未把旧return直接当新合同基线。

保留39D估计态、四维动作及连续learned stage、点补偿、Route A最终一致性、0.060×stage N加载目标及6mN余量、qualified连续支撑与丢失处理。controller/actor无新增truth/contact-force/evaluator输入。控制/阈值/动力学相关源码及配置核对不变，`LandingEvaluator.consume`可执行AST与原冻结相同。旧归档全部6,312条原始观测逐行回放parent，确定性动作最大差0；未新增物理基线交互。

终止事件最终定向25项通过；新增warm-start/协议12项包含在唯一整体回归中。**唯一一次`tests/landing_v2`：114 passed，9条既有rl_games/PyTorch弃用警告**，依赖未升级。独立审查发现并在物理前修复“返回交互先入账”和“technical stop否决GO”两项，RED复现后4项定向GREEN通过，未再跑整体回归。SDK源码确认`_get_dones → _get_rewards → reset`。无Kit合成stock优化器验证与本轮物理训练分开记录。

## 学习与安全接近诊断

协议`landing-v2-support-load-ppo-20261117-01`；combined_warm、scenario seeds1000–1127、N16、H64、minibatch1024、5 mini epochs、固定LR3e-5、gamma.99/tau.95、CPU物理/CPU learner/单线程；其余stock PPO/GAE/网络及sigma方式沿用。物理100Hz、policy25Hz、10秒期限及原0.12秒真实支撑/0.40秒卸载/1秒零输出保持不变。

全部20个真实首minibatch的mu/sigma/logp/ratio误差均0，真实LR全为3e-5，input RMS digest不变。最大单update flight KL=0.00293816，最大累计parent probe KL=0.03842966，低于预登记0.03/0.15限制。u010/u020累计parent KL分别0.00959203/0.03842966；相对parent四维clipped动作MAE分别`[.00417,.01185,.02419,.00963]`和`[.00486,.00607,.05107,.02116]`。sigma最大绝对变化0.00041652。没有BC标签MSE或历史no-progress早停。

训练80个自然结束回合：36 success、44 deadline，fatal/premature/control_abort各0；实际+80事件36次、−30事件44次，每回合与结局一致。末尾16个回合标记UNFINISHED，未伪造失败；20个rollout均完整，部分rollout消耗0。终止事件、真实前向、critic与value尺度见[updates.csv](../../benchmarks/landing_v2/support_load_ppo_v1/updates.csv)。

value RMS均值0.107063→0.086233，方差0.00389659→0.00491973，count15361→56321；input RMS所有buffer变化0。stock归一化critic loss首/末update为0.064085/0.702468；末update的stock prepared old_values均值/标准差−0.1870/0.1585，returns为−0.4316/0.8271。回合分布与目标尺度变化明显，这些值不能证明critic已收敛；没有单独重置critic来掩盖不适配。

| 全32例接近诊断 | 冻结parent | 新u020 |
| --- | ---: | ---: |
| 首触地平均时间（秒） | 6.22875 | 5.69156 |
| 前2秒高度推进（米） | .15835 | .17769 |
| 前4秒高度推进（米） | .41345 | .44950 |
| 到0.5/0.3/0.1米平均时间（秒） | 2.762/4.232/5.548 | 2.545/3.848/5.045 |
| 前2秒平均z动作 / stage | −.4648 / .5670 | −.4912 / .5630 |
| 前4秒平均z动作 / stage | −.4978 / .6594 | −.5334 / .6578 |
| 首接触法向 / 切向速度均值（m/s） | −.12788 / .04749 | −.13136 / .04659 |
| 首接触姿态角均值（rad） | .01208 | .01185 |
| 每回合峰值接触力均值 / 全面板最大值（N） | .76681 / 1.16938 | .75444 / 1.08591 |
| qualified支撑中断次数均值 | 1.84375 | 1.78125 |

高度推进以首个已解算样本为参照；速度为首个接触已解算采样中的甲板相对速度，负法向表示沿甲板法向接近，不能直接解释为连续时间入射碰撞速度。z动作更偏下降而前段平均stage接近原水平；数据支持更早推进至接近/支撑链，没有指定更猛的末段速度目标。各seed存在接触采样速度差异，未仅用均值掩盖，完整值见[逐seed表](../../benchmarks/landing_v2/support_load_ppo_v1/episodes.csv)。

原五条deadline的完整链如下，时间均为秒；所有新成功都保留原裁判时长。

| 原失败 | 原首触地→新首触地 | 新真实支撑达标 | 实际卸载开始/完成 | 保持完成 |
| --- | --- | ---: | --- | ---: |
| moving/2002 | 9.36→7.08 | 7.41 | 7.44/7.84 | 8.84 |
| rotating/2000 | 8.58→7.52 | 7.89 | 7.92/8.32 | 9.32 |
| rotating/2004 | 8.79→7.78 | 8.01 | 8.07/8.47 | 9.47 |
| combined/2000 | 8.88→7.66 | 7.99 | 8.02/8.42 | 9.42 |
| combined/2002 | 9.31→7.10 | 7.38 | 7.41/7.81 | 8.81 |

逐seed表还保留实际控制权交接、加载开始/最大加载、最终施加推力、支撑中断、接触力及各阶段时间。改进体现为更早接近和完成原支撑链，没有把失败改名成成功。128个新评价的事件数：u010=30成功/2失败，u020=32/0，确认parent=32/0，确认candidate=32/0；trace事件与episode记录一致，累计奖励求和误差最大低于8×10⁻⁶。

## 账本、结果与限制

| 消耗 | 预留 | 实际返回 |
| --- | ---: | ---: |
| 唯一训练 | 20,480 | 20,480 |
| u010开发，32 attempts | 8,000 | 6,082 |
| u020开发，32 attempts | 8,000 | 5,932 |
| 新种子parent，32 attempts | 8,000 | 6,323 |
| 新种子candidate，32 attempts | 8,000 | 5,731 |
| 合计 | **52,480** | **44,548** |

每评价episode先预约250，提前完成不退款。全部调用与返回相同，无中断/未知返回；Adam100次预约、100次返回。三个历史账本的内容哈希及mtime均未变化，仍COMPLETE；新账本独立封账。CSV共160行，其中32行是复用的旧基线，新增评价只有128次。

确认面板的原始runtime/ledger辅助`retained_keys/lost_keys/new_keys`仍以2000–2007开发键计算，跨seed字段不适用，未用于新种子晋级判定。本报告、summary和CSV按相同`(profile,seed2008–2015)`直接重算确认配对：新增0、丢失0、保留32。原始文件保持原样；总数、逐profile、安全门槛和候选对parent的判定使用正确确认面板计数。冻结后没有修改源码/参数或追加交互。

fingerprints中的`metadata.params`是冻结前抓取的通用AGENT_CFG语义参照；实际执行设置另列于`executed_resolved_params`，取自u020 manifest，并由protocol、checkpoint和每update日志交叉核对，确为H64/固定3e-5。

完整证据：[summary](../../benchmarks/landing_v2/support_load_ppo_v1/summary.json)、[episodes](../../benchmarks/landing_v2/support_load_ppo_v1/episodes.csv)、[updates](../../benchmarks/landing_v2/support_load_ppo_v1/updates.csv)、[budget](../../benchmarks/landing_v2/support_load_ppo_v1/budget.json)、[initialization](../../benchmarks/landing_v2/support_load_ppo_v1/initialization.json)、[validation](../../benchmarks/landing_v2/support_load_ppo_v1/validation.json)、[commands](../../benchmarks/landing_v2/support_load_ppo_v1/commands.sh)、[fingerprints](../../benchmarks/landing_v2/support_load_ppo_v1/fingerprints.json)。checkpoint、gzip trace及原始日志保持在ignored的`outputs/landing_v2/support_load_ppo_v1/`。

实现提交依次为`f3f0eed`（终止事件）、`f5a2f09`（warm-start/协议）、`bc85cb2`（执行/证据工作流）、`cee421c`（冻结前审查修复）；结果另行提交。执行选择沿用用户给定方案和指定目录，在新分支原地工作，避免移动既有ignored权重与归档；未引入额外方案或工作区。未来使用不同目录时须显式提供这些本地资产。最终结果不支持把H64、LR、事件修正或联合微调的各自贡献分开解释。
