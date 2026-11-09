# RL Project Final Research Target

更新日期：2026-09-12

> 本文件冻结 `/home/j/Isaac_RL_Projects/quadcopter_waypoint` 在毕业论文中的最终研究定位。它不删除、不重解释任何历史 benchmark、checkpoint、诊断或已完成阶段；但从 2026-09-12 起，若旧路线图把 Continuous-Stage Hierarchical RL 作为“论文必须完成的第一创新点”，该优先级被本文件取代。

## 1. 本项目的新定位

RL 不再作为论文能否完成的必做核心创新。

论文主线已经收敛为：

```text
Contact-Feasible Landing Window
+
Contact-Point Impact-Aware Terminal NMPC
```

其权威实现位于：

```text
/home/j/ws_aruco_landing
```

本 RL 仓库承担三类职责：

1. **可信接触仿真与高并行 stress-test 平台**；
2. **保留 Direct RL / actor-preserving PPO / hierarchical RL 的历史 benchmark 与方法演化证据**；
3. **仅在模型驱动安全可行集冻结后，条件式研究 learning-based feasible-opportunity selector。**

## 2. 当前第一优先级：先修复接触仿真可信性

当前已完成诊断表明：

```text
S7 = FAIL
S7-Diagnosis-4 = V2
most likely bottleneck = policy-rate absolute moving-deck pose rewrite / contact-manifold continuity
```

因此，在继续 PPO、调整 reward、增加 training iterations 或重新设计 continuous stage 前，必须先完成：

> **physics-rate physically consistent moving-deck update semantics + contact retention qualification。**

最低要求：

```text
moving/rotating deck motion continuous at physics semantics
contact manifold not destroyed by policy-rate state jumps
contact / safe-contact / settle semantics have physical-time meaning
rebound / separation can be attributed to dynamics rather than update artifacts
old benchmark version and new corrected physics version are explicitly separated
```

在该 gate 通过前：

```text
S7 retry = blocked
S8 = blocked
large-scale PPO training = blocked
reward/controller/contact-threshold tuning = blocked
```

## 3. 历史 RL 工作全部保留

以下结果继续保留，不删除、不改写：

```text
Direct RL: 22D → collective thrust + xyz moments
actor-preserving PPO
Fixed-Stage PX4-Compatible Hierarchical RL
Continuous-Stage Hierarchical RL
Sea-State / perception / adaptation diagnostics
```

它们在论文中的价值调整为：

```text
Direct RL               → 证明端到端策略在冻结仿真任务中能形成高成功率 landing skill
actor-preserving PPO     → 训练稳定性 / skill-retention 前期研究
Fixed-Stage hierarchical → PX4-compatible high-level reference interface exploration
Continuous-Stage         → learned reference + terminal commitment 的结构性诊断证据
Sea-State/perception     → robustness / distribution-shift supporting evidence
```

历史 96.74% settled landing 等结果只能按原 benchmark 语义报告，不能贴到新的 contact-feasible model-based system 上。

## 4. 条件式最终学习目标：Feasible-Opportunity RL Selector

只有满足以下前置条件才允许把 RL 再提升为新方法模块：

```text
A. /home/j/ws_aruco_landing 已输出冻结的 feasible candidate set
B. terminal NMPC / PX4 execution chain 已通过独立验证
C. safety / contact feasibility 由 deterministic filter 保证
D. greedy / deterministic search selector 存在可重复的短视或累计代价问题
```

此时 RL 的动作空间应收缩为：

```text
WAIT
or
select candidate c_i from C_feasible(t)
```

RL 不再直接输出：

```text
motor command
body wrench
attitude command
raw touchdown safety override
```

建议 observation 使用：

```text
current relative motion
candidate touchdown interval features
execution margin
prediction uncertainty / trusted horizon
observation age / quality
remaining mission time
previous wait / recover history
candidate cost / feasibility margin
```

核心研究问题是：

> 在相同 deterministic feasibility set、相同 terminal controller、相同 safety filter 下，学习型 selector 是否能比 greedy / myopic search 更好地权衡等待时间、机会保留、恢复次数、能量与最终着陆成功？

## 5. Promotion / Stop Rule

如果 deterministic search 已经达到与 RL 相同或更好的 safety-efficiency tradeoff，则：

```text
RL selector = extension / negative result
论文主线不受影响
```

只有在：

```text
same feasible set
same controller
same evaluation protocol
same compute budget class
```

下，RL 对累计任务指标具有稳定收益，才允许把它提升为论文额外学习贡献。

不得通过让 RL 绕过安全约束、使用额外 ground truth 或获得更有利 simulator input 来制造优势。

## 6. 与模型驱动项目的接口边界

`/home/j/ws_aruco_landing` 负责：

```text
6DoF deck estimation / prediction
prediction uncertainty calibration
contact-point state
execution residual qualification
Contact-Feasible Landing Window
Impact-Aware Terminal NMPC
PX4 SITL / HIL
```

本仓库不得重复实现另一套独立 landing-window safety logic 作为论文主方案。

如果后续实现 RL selector，应使用明确版本化的接口输入：

```text
C_feasible(t)
candidate features
safety margin
trusted horizon
execution margin
```

selector 输出 candidate id / WAIT 后，仍必须经过 deterministic contract enforcement，再交给模型驱动执行链。

## 7. 本项目当前完成标准

即使最终不再训练新的 RL policy，本项目只要完成以下内容，也能形成论文有效支撑：

```text
1. moving-deck contact physics corrected and qualified
2. unified contact / rebound / settle evaluator frozen
3. historical Direct / hierarchical RL evidence preserved and reproducible
4. old-vs-corrected physics semantics clearly separated
5. contact-aware stress-test scenarios available for the thesis main method
```

只有完成以上基础后，才决定是否进入 Feasible-Opportunity RL Selector。

## 8. 明确停止继续扩张的方向

论文主线完成前，不再默认投入：

```text
为了让 Continuous-Stage S7 通过而反复调 reward
无边界增加 PPO iterations / seeds
继续扩大 Sea-State 参数直到策略失败
RL 直接学习 terminal attitude / motor-level control
在 contact physics 未修复时比较 landing success
把旧 checkpoint 重解释为新 contact-feasible task checkpoint
```

## 9. 当前唯一高价值下一目标

当前 RL 仓库的最近目标冻结为：

> **先建立可信的 physics-rate moving-deck contact / rebound / settle 仿真语义。**

它既是旧 Continuous-Stage 诊断的必要收口，也是新论文 contact-feasible / impact-aware 主线进行任何高并行接触实验之前必须通过的基础设施 gate。
