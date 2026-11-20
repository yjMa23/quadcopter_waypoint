# 定向验证与账本复算

在本地隔离工作树执行以下命令。复算只读已保存证据，无需启动 Isaac Sim。

```bash
cd /home/wlsea1/quadcopter_waypoint-cold-start-recovery-v1
recovery_python=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
recovery_bench=benchmarks/landing_v2/cold_start_recovery_v1
export OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export PYTHONPATH=/home/wlsea1/quadcopter_waypoint/.deps/physics-rate/site-packages:source/quadcopter_waypoint
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
recovery_check=$(mktemp -d)
"$recovery_python" scripts/landing/sea_deck_gap_v1.py directed --record "$recovery_check/directed.json"
"$recovery_python" scripts/landing/cold_start_recovery_v1.py rebuild \
  --output-dir "$recovery_bench/recorded" --report-dir "$recovery_check"
"$recovery_python" "$recovery_bench/analyze_anchor_stop.py" --output "$recovery_check/anchor_stop.json"
for file in qualification.json anchors.json summary.json anchor_stop.json startup.png diagnostic.png; do
  cmp "$recovery_bench/$file" "$recovery_check/$file" || exit 1
done
```

所用定向测试及源码散列见 [定向结果](directed_recovered.json)。旧训练测试文件继续沿用历史定向排除项，涉及隔离树缺失的历史权重及旧 mock。 [历史全目录旁检](../../../docs/landing_v2/reset_consistency_v1.md)

## 实际执行记录

下列命令记录本轮已经使用的流程。实时入口在固定输出目录下读取现有账本并锁定执行顺序。原始 gzip 成员和该次登记及退出标记保存在 `recorded/superseded`。资格工件中的物理候选散列覆盖求解前的工作代码与冻结配置。

```bash
"$recovery_python" scripts/landing/cold_start_recovery_v1.py freeze \
  --directed "$recovery_bench/directed.json"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 \
  "$recovery_python" scripts/landing/cold_start_recovery_v1.py run
"$recovery_python" scripts/landing/cold_start_recovery_v1.py freeze \
  --directed "$recovery_bench/directed_recovered.json" --recover-truncated-audit
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 \
  "$recovery_python" scripts/landing/cold_start_recovery_v1.py run
```

每个 worker 的 `events.jsonl` 登记准入、调用、回包、原生求解和原终止行。`samples.jsonl.gz` 保存原生、SDK、传感器和控制的逐拍数值。完整回合的 `trace.jsonl.gz` 保留原 runner 的动作输入和策略结果。 [登记](manifest.json) · [资格](qualification.json) · [锚点](anchors.json) · [锚点技术停止复算](anchor_stop.json) · [汇总](summary.json)
