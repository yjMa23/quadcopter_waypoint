# v2 自动 reset 接触审计候选

首个新锚点 h090 / 60000 / u020 在第 174 次公开调用内中止。独立回调计得 696 次回合求解和 2 次 SDK 启动求解，公开账本只保存 173 次返回。最后一个求解与随后的自动 reset 均使用全局样本 ID 698，旧审计两次读到 0.2771618664 N。归档复算保持原来的失败诊断。 [原始预算与状态](../../benchmarks/landing_v2/cold_start_recovery_v1/summary.json) · [停止证据](../../benchmarks/landing_v2/cold_start_recovery_v1/anchor_stop.json)

固定版 Isaac Lab 的 reset 清空接触力矩阵和历史，将传感器缓存标记为过期。读取 `.data` 会触发刷新，从 PhysX 取回上次求解的接触力并写回已清空的历史。候选审计直接读取 SDK 缓存副本。已求解行在原真值路径读取后保存 deck、ground 接触力（N）和全局、回合、回合内样本 ID。reset 行保存当前力及历史最大力，并单独附上上一求解的副本，标记为 `fresh=false`。首次冷 reset 没有已审计的求解，因此上一求解字段为空。t=0 的接触事件及当前原生力也为空。门限仍要求 reset 清空缓存和估计器，原终止和控制逻辑沿用。 [接触快照](../../source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/backends/isaac.py) · [逐拍检查](../../scripts/landing/_cold_start_checks.py)

定向回归覆盖 SDK 惰性刷新副作用、前一次求解的非零力、冷 reset、共享全局 ID 的连续 reset，以及伪标为当前求解的旧力。旧归档仍由原协议回放。候选只接受过离线检查，其运行源码散列与旧资格不同，原生仿真资格需按最终候选重新登记。 [定向命令](../../benchmarks/landing_v2/cold_start_recovery_v1/commands.md)

## 累计准入

上一轮账本保留 17 次尝试、417 次公开调用（416 次返回）、1,682 次物理采样。12 次短探针和 1 次锚点尝试已计费。原 74 次累计上限仅剩 57 次，而原完整结果至少还需 58 次完整回合。按最终候选重新验证 11 段启动，最低需要以下累计上限。

| 类别 | 已用 | 需新增 | 最低累计上限 |
| --- | ---: | ---: | ---: |
| 全部尝试 | 17 | 69 | 86 |
| 短探针 | 12 | 11 | 23 |
| 锚点尝试 | 1 | 8 | 9 |
| 独立重复 | 0 | 2 | 2 |
| 正式评估 | 0 | 48 | 48 |

以每段新探针 5 次公开调用、完整回合最多 250 次、每次调用 4 个求解、9 个新 worker 各 2 次 SDK 启动求解预留。预计最坏累计为 14,972 次公开调用和 59,920 次物理采样，分别低于 15,000 和 64,000。上述 86 次仅覆盖无新增技术失败的一轮。原登记的上限和结果继续保留，追加名额需要明确授权。

## 续跑与复算

`cold_start_recovery_v1.py --contact-v2` 复用原逐拍和配对运行器，固定使用 `benchmarks/landing_v2/cold_start_recovery_v2` 和对应的 `outputs/landing_v2/cold_start_recovery_v2`。登记前重算已有两个轮次的原始账本，核对归档散列和累计消耗，再预留完整的新矩阵。11 段启动资格从零建立，旧账本的槽位只参与累计计费。父、子进程均在启动 Kit 前校验冻结登记和准入。接触审计 v2 是实时及复算的逐行要求。

以下为预算获得明确授权后的登记与执行命令。`recovery_python` 及环境变量沿用 [原执行环境](../../benchmarks/landing_v2/cold_start_recovery_v1/commands.md)。登记用的授权记录引用用户确认，绑定工作树及已消耗账本，并列明累计上限。

```bash
recovery_bench=benchmarks/landing_v2/cold_start_recovery_v2
recovery_raw=outputs/landing_v2/cold_start_recovery_v2
mkdir -p "$recovery_bench"
"$recovery_python" scripts/landing/sea_deck_gap_v1.py directed --record "$recovery_bench/directed.json"
"$recovery_python" scripts/landing/cold_start_recovery_v1.py --contact-v2 freeze \
  --directed "$recovery_bench/directed.json" --authorization "$recovery_bench/authorization.json"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 \
  "$recovery_python" scripts/landing/cold_start_recovery_v1.py --contact-v2 run
"$recovery_python" scripts/landing/cold_start_recovery_v1.py --contact-v2 rebuild \
  --output-dir "$recovery_raw" --report-dir "$(mktemp -d)"
```
