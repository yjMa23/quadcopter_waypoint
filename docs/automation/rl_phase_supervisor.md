# RL 本机有界阶段操作说明

日期：2026-11-27，Asia/Hong_Kong。
实施状态以 docs/superpowers/plans/2026-11-27-phase-fusion-work/progress.md 和运行记录为准。本文提供已实现接口，服务切换与实测证据另行登记。

## 目录与所有权

工作树：/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01；DevSpace-WLSEA1 workspaceId=ws_3ad8b4dd46。沿用现有ID，不另建桥接。
RUNTIME=/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/service。

- active_phase.json：当前投递所有者、phase摘要与deadline。
- foreground_lease.json：普通前台投递所有者与到期时间。
- last_phase.json：最近已结束阶段的持久交接索引。
- phases/<phase_id>/manifest.json：规范化冻结清单。
- state.json：动作、证据、预算和终态权威；process.json/heartbeat.json/active_child.json：进程与心跳；roles/：每次独立会话证据；owner/：只读分析回执；intents/、relay_steps/：软件合同绑定；events.jsonl：辅助计时。

可读状态不等于拥有投递权。控制文件中的镜像不能替代权威文件；不能手工删除权威文件解锁。保留所有原失败、旧预算、源仓库和候选。按2026-11-30用户授权，每阶段完成后提交并推送对应开发/候选分支；不自动合并或强制推送。

## 冻结清单

schema_version=1，必须有runtime、phase_id、goal、mission(path/sha256)、control_path、deadline_unix、anchor(job_id/candidate_commit/candidate_tree)、budget、allowed_paths、inputs、transitions、completion。
inputs键是绝对文件路径，值是原始字节SHA256。mission单独固定原始SHA。软件模板的verification_sha256绑定检查输入。整体manifest使用scripts.dual_ai.contracts.digest计算规范化摘要，不使用文件raw SHA代替。

ANALYZE只接受已固定系统Python argv，脚本与所有绝对路径参数必须在inputs里；-B必需，首次归档分析使用-I -S -B。每个recipe还固定inputs、expected_outputs、requires、timeout_seconds。SUBMIT接受已冻结合同模板及verification_sha256，不由模型生成任意命令。完成谓词仅来自真实绑定回执；模型文字不构成通过。

上线硬上限为3个软件job/8次阶段角色调用/24次总模型调用/6次软件尝试/1800秒；可将实际阶段限制得更小。首个归档试运行max_jobs=0、job_attempts=0，真实阶段4次角色调用，影子阶段2次。软件模板上限2次尝试/5次调用/900秒。阶段实际激活前登记now+允许时长的绝对deadline，恢复不得重写。

## 常用命令

以下路径占位符须替换为实际绝对路径和已验证摘要；所有命令在上述工作树内执行。

```bash
/usr/bin/python3 -B -m scripts.dual_ai.phase start --manifest ABSOLUTE_MANIFEST --sha256 CANONICAL_SHA256 --poll 1
/usr/bin/python3 -B -m scripts.dual_ai.phase status --runtime ABSOLUTE_RUNTIME --phase PHASE_ID
/usr/bin/python3 -B -m scripts.dual_ai.phase stop --runtime ABSOLUTE_RUNTIME --phase PHASE_ID
```

影子模式在start后加--shadow：运行一次提案与独立审查，记录STOPPED，不执行归档分析或提交软件。影子/真实必须使用不同phase_id和清单，不能用相同ID改变模式。start会启动带真实进程身份的本机runner，并在ready后返回；提交回执不是阶段完成。runtime内状态可以恢复原manifest与摘要，但任何输入/清单变化必须阻止新动作。

前台需要独占普通任务调度时：

```bash
/usr/bin/python3 -B -m scripts.dual_ai --runtime ABSOLUTE_RUNTIME claim-foreground --owner OWNER_ID --expires-at ABSOLUTE_UNIX
/usr/bin/python3 -B -m scripts.dual_ai --runtime ABSOLUTE_RUNTIME submit --contract ABSOLUTE_CONTRACT --request-id REQUEST_ID --foreground-owner OWNER_ID
/usr/bin/python3 -B -m scripts.dual_ai --runtime ABSOLUTE_RUNTIME release-foreground --owner OWNER_ID
```

resume同样带--foreground-owner。启动phase前释放foreground权威租约及兼容镜像，phase会自行取得active_phase。不能一边保留前台租约一边要求phase夺取调度。

## 故障处理

1. 先读取state和真实进程身份；传输断开不等于任务失败。原runner还活着时不另起。
2. runner退出但owned子进程仍活着，保持归属直到受控退出，不按裸PID/模糊进程名杀其他任务。
3. 可恢复的中断使用同一phase/manifest/digest，保留调用记录、原deadline、intent和确定性request_id。已有请求只做幂等恢复，绝不新建ID重复投递。
4. 隔离/权限资格失败、冻结输入变化、证据不一致或预算耗尽均停止；不存在自动重置预算或绕过证书的恢复。
5. 终态先完成owned清理，再发布last_phase并释放active_phase。cleanup_pending期间不要启动第二个阶段。清单损坏后只允许依照原绑定身份完成清理，不能借清理恢复新执行权。
6. 模型发现超范围新研究问题，输出NEEDS_RESEARCH_DECISION交给ChatGPT；项目级复核可登记下一有界阶段，旧阶段不续命。

## 加载代码与原服务

只在空闲、无排队job、无owned子进程且由前台租约保护时，使用既有生命周期命令stop后start。start单独执行会复用旧服务，不能假定磁盘改动已经加载。确认旧身份退出、新身份ready及source_sha256与冻结模块一致。backend.py/state.py/原生权限证书保持不变。不要修复正常DevSpace或Tunnel，不建立第二个服务/自动任务。

```bash
/usr/bin/python3 -B -m scripts.dual_ai --runtime ABSOLUTE_RUNTIME stop
/usr/bin/python3 -B -m scripts.dual_ai --runtime ABSOLUTE_RUNTIME start
/usr/bin/python3 -B -m scripts.dual_ai --runtime ABSOLUTE_RUNTIME status
```

## 阶段 Git 交付（2026-11-30 用户授权）

每阶段开发及必要独立验收完成后，由owner在同轮执行：核对本阶段改动和候选身份 → Git commit（已有准确提交则复用）→ 普通push至已核实远端的明确开发/候选分支 → 读取远端ref核对SHA → 保存收据并在简报中报告。具体范围和异常处理见 docs/automation/rl_coordination_execution_policy.md 的“每阶段完成必须提交并推送”。

底层PHASE_COMPLETE/ACCEPTED仍只表示其原有软件语义；完整阶段交付还必须有commit与远端核验。commit/push不加入只读checker，不重写冻结合同或预算，不自动合并、强推、变基或更改研究默认。dirty detached桥接目录不得全量提交；从实际job和候选工作树确定应发布的精确commit。无upstream但阶段分支明确时建立同名远端跟踪；detached候选允许用精确commit发布到独立阶段分支。

每次收据记录阶段、分支、commit、提交范围、检查结论、push结果、远端SHA及核验时间。网络/认证/非快进拒绝时保留本地提交并标明“已提交、推送阻塞”，禁止把未核实的推送写成成功。新工作包引用当前规范时更新前瞻登记的原始SHA，历史冻结记录保持原样。

## 交接和项目验收

小时任务先读active_phase与实际进程；活跃时观察/汇报，终态后读取last_phase、原始回执、实际候选和固定检查，再做项目级验收。按2026-11-30协调规则，将已知相邻软件缺口、实际接线与文件/运行资格整为完整里程碑；短作业启动不是默认退出条件，本轮有执行条件就跟到终态、独立审核并交接。phase完成仅引用最终候选有效证据，旧anchor证据保留为历史前置。原每小时频率不变；本机处理范围内的软件接续，ChatGPT承担新的研究判断。现有phase只支持软件与只读分析，原生实验必须单独前瞻登记，不能伪装成ANALYZE。必须以最近3个真实端到端交接验证持续提速，不能承诺一轮试跑消除所有等待。

每轮报告本次阶段的已完成/剩余步骤、实际预算及退出原因，并单列R1–R8最终验收。首次实跑只新增归档诊断，不授权physics、policy推理、训练或正式评价，也不改变研究默认基准。实际观测时间写入阶段记录；没有真实后继软件job时，不能把分析→完成规划的时间冒充软件job→job交接。
