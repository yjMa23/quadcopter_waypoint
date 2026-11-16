# landing_v2 support_load_v1：GO（开发面板）

2026-11-16。同一冻结u020 actor/input RMS下，完整“加载→估计安全支撑→卸载”机制使成功 **14/32→27/32**；新增13、丢失0、保留14，旧BC六个成功场景全部保留。达到预登记GO门槛；这是控制/估计对照，未训练新RL策略，不是盲测、多seed方法验收或实机成功。

| Profile | 成功：旧→新 | Premature：旧→新 | Deadline：旧→新 | 真支撑/实际卸载/零输出保持：旧→新 |
| --- | ---: | ---: | ---: | --- |
| approach_static | 6→8 | 2→0 | 0→0 | 6/6/6→8/8/8 |
| moving_warm | 4→7 | 3→0 | 1→1 | 5/4/4→8/7/7 |
| rotating_warm | 1→6 | 7→0 | 0→2 | 1/1/1→8/8/6 |
| combined_warm | 3→6 | 4→0 | 1→2 | 4/3/3→8/8/6 |
| 总计 | **14→27** | **16→0** | **2→5** | **16/14/14→32/31/27** |

末列按终止时原裁判的0.12s/0.40s/1.00s计时器达标统计。两组均32/32真实首次接触；新组fatal=0、非成功control_abort=0，premature+abort=0≤8，各类≥4/8。旧premature标签包含3次recovery-abort，保持历史评价原样。真实卸载与保持增加，改善明确发生在触地后的承载与接管阶段。

逐seed新增/丢失/保留、elapsed和阶段里程碑见[32行配对CSV](../../benchmarks/landing_v2/support_load_v1/episodes.csv)、[结果JSON](../../benchmarks/landing_v2/support_load_v1/summary.json)。新增deadline为rotating/2000、2004及combined/2000；原moving/2002、combined/2002仍deadline。五例首次触地8.58–9.36s，末段时间不足：四例已卸载，保持仅0.02–0.73s；一例卸载仅0.35s。保留成功完成时间差中位数−0.045s，范围−0.97至+0.84s。

修复保留39D、四维动作和连续learned stage，使用固定stage相关加载目标、带模型余量的因果载荷proxy及严格连续qualified dwell；掉点、确认丢失、abort和正常卸载分开。Route A最终加速度/FF/姿态一致。未改变期限、裁判、安全标准或奖励。结果支持“支撑机制是本开发面板可修复的瓶颈”，但加载、资格、去抖和最终slew的贡献未分别隔离。模型误差余量未获得实机资格化；详见[机制与限制](support_load_v1_mechanism.md)、[轨迹核对](../../benchmarks/landing_v2/support_load_v1/trace_checks.json)。

代码/配置于评价前冻结在 **`e1c5f8b7a0b66c6e676920290acd986d33fe77c8`**，合同版本`route-a-support-load-v3`；显式登记旧actor仅评价兼容关系，原严格检查保留。旧u020基线经源码、manifest和执行合同核对复用。固定checkpoint SHA256为`206ca0cf6d08149b8333da1be3e57db37e83a3db341983fa60948cf3219b54b6`；RMS/配置/源码/trace指纹及真实命令见[证据目录](../../benchmarks/landing_v2/support_load_v1/)。

预算已关闭：**32/64 attempts，8000/16000预留transitions，6312实际调用/返回**；额外smoke/debug/中断/重试均0，teacher/BC/PPO学习实验均0。新增定向22项通过；唯一整体回归85通过、3项历史合同fixture失败，局部声明原合同后这3项定向通过，未再次整体运行。原无Kit合成stock优化器测试未改变冻结actor；[验证记录](../../benchmarks/landing_v2/support_load_v1/validation.json)保留全部结果。大trace、checkpoint及原始日志保持ignored。

唯一下一轮建议：冻结本轮机制，以u020初始化且固定input RMS，做一次预登记PPO学习对照，目标减少接近/下降耗时，保留当前奖励与连续stage接口。本轮到此停止；未自动开始teacher、BC、PPO、GPU物理/学习、SITL或硬件，未合并、未推送。
