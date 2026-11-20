# 接触审计 v2 的执行与复算

原目标继续使用 v1 的冻结波列、场景、方法和配对槽位。新登记绑定用户授权、累计预算、最终候选源码和逐拍接触审计 v2。 [原目标](../cold_start_recovery_v1/goal.md) · [授权记录](authorization.json) · [新登记](manifest.json)

```bash
cd /home/wlsea1/quadcopter_waypoint-reset-contact-audit-v1
recovery_python=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
recovery_bench=benchmarks/landing_v2/cold_start_recovery_v2
recovery_raw=outputs/landing_v2/cold_start_recovery_v2
export OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export PYTHONPATH=/home/wlsea1/quadcopter_waypoint/.deps/physics-rate/site-packages:source/quadcopter_waypoint
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
```

## 离线复算

复算读取归档并重做因果和原生逐拍检查、终止指标和配对比较。该命令无需启动 Kit。

```bash
recovery_check=$(mktemp -d)
"$recovery_python" scripts/landing/cold_start_recovery_v1.py --contact-v2 --resume-formal-export rebuild \
  --output-dir "$recovery_bench/recorded" --report-dir "$recovery_check"
for artifact in qualification.json anchors.json summary.json startup.png diagnostic.png; do
  cmp "$recovery_bench/$artifact" "$recovery_check/$artifact" || exit 1
done
```

## 现场登记的执行命令

这些命令记录本轮的执行方式。运行输出使用固定目录和追加账本。检查已存结果时使用上面的复算命令。

```bash
"$recovery_python" scripts/landing/sea_deck_gap_v1.py directed --record "$recovery_bench/directed.json"
"$recovery_python" scripts/landing/cold_start_recovery_v1.py --contact-v2 freeze \
  --directed "$recovery_bench/directed.json" --authorization "$recovery_bench/authorization.json"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 \
  "$recovery_python" scripts/landing/cold_start_recovery_v1.py --contact-v2 run

"$recovery_python" scripts/landing/sea_deck_gap_v1.py directed \
  --record "$recovery_bench/directed_export_resume.json"
"$recovery_python" scripts/landing/cold_start_recovery_v1.py --contact-v2 prepare-formal-resume \
  --directed "$recovery_bench/directed_export_resume.json"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 \
  "$recovery_python" scripts/landing/cold_start_recovery_v1.py --contact-v2 --resume-formal-export run
```

`events.jsonl` 保留准入、公开调用与返回、独立 post-solve 回调和终止行。`samples.jsonl.gz` 保存逐拍原生读回、SDK、接触审计、策略输入与控制。`trace.jsonl.gz` 保存原评估运行器的公开动作和接触指标。

原首槽的技术停止与已完成回合保存在 `recorded/formal`。恢复登记从其原始终止行和逐拍记录重建 1 个完成槽位，`recorded/formal-resume` 保存其余 47 个槽位。 [原停止汇总](pre_export_resume/summary.json) · [等效证明与恢复登记](formal_export_resume.json)
