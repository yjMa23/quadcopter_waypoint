# T0–T9 execution checklist

| Task | 本轮结果与验证 |
| --- | --- |
| T0 | 原地建分支，三份预期文档提交；旧目标原样归档；ab8505b本地tag保留 |
| T1 | PX4纯合同7测试PASS；实际SITL NOT_RUN；依赖/版本未知项分列 |
| T2 | 双侧刚体补偿、旋转transport、ENU/FLU/wxyz、39D schema/hash与一致root-link状态通过 |
| T3 | 因果SensorPacket→StateEstimate，真值分离；实际20ms延迟，真实sensor/truth/future边界回归通过，误报/漏检保留；视觉未实测 |
| T4 | 轨迹导数/净空/旧stress范围测试；新旧1/16 CPU reset/readback通过；GPU新物理未资格化 |
| T5 | 完整参考约束与同一最终加速度的姿态/推力协调；surrogate PASS，真实PX4未验收 |
| T6 | SDK直接基类、完成子步一次消费、last-substep接管、intrinsic/external wrapper、部分reset与日志/动作无干预通过 |
| T7 | reward冻结；同一step公开rules/fixed/learned入口；移动19/32、旋转20/32、组合22/32，失败不删除 |
| T8 | 已执行有界pilot：四run各500、PPO共768000；全部最终0/32。教师预算FAIL（至少257，保留256）；BC30/BC-init探索性，不称合规学习成功 |
| T9 | 完整历史一次312pass/4缺件；最终新版46pass；独立审查一次与修复；四视频/轨迹/真实checkpoint/hash/命令交付；未合并推送 |

本清单记录既定计划的执行范围及失败，不把NOT_RUN或失败改写为通过。详见[acceptance](acceptance.md)。
