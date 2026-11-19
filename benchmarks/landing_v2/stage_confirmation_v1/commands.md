# 复算与原始证据

工作目录为 `/home/wlsea1/quadcopter_waypoint-stage-confirmation`。冻结启动参数、运行预算和散列见 [manifest](manifest.json)。实际启动命令、源码提交、严格加载、仿真与原始工件散列见 [run_evidence](run_evidence.json)。

- [新逐尝试账本](episodes.jsonl.gz)覆盖登记槽位，保留原终结行、公共步账本计数、初始场景指纹、阶段与峰值证据。
- [旧开发账本](old_episodes.jsonl.gz)来自上轮 96 个已保存回合，不计入新运行预算。
- [新旧汇总](summary.json)含轮次分母、每个配对差值、力和时长区间、分阶段时长与峰值、接触质量和最坏值。
- [代表轨迹索引](representatives.json)记录按预登记规则选出的种子、样本路径和半开公开步范围。大体积的全量 100 Hz 原始轨迹仍保存在工作树的 ignored `outputs/` 中。 [代表轨迹图](representative_trajectories.png)

## 验证与复算

```bash
stage_python=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
stage_bench=benchmarks/landing_v2/stage_confirmation_v1
stage_raw=outputs/landing_v2/stage_confirmation_v1/evaluation
stage_old=/home/wlsea1/quadcopter_waypoint-method-value
stage_imports=/home/wlsea1/quadcopter_waypoint/.deps/physics-rate/site-packages:source/quadcopter_waypoint
stage_rebuild=$(mktemp -d)

env PYTHONNOUSERSITE=1 PYTHONPATH="$stage_imports" "$stage_python" -m pytest -q \
  tests/landing_v2/test_stage_confirmation_v1.py tests/landing_v2/test_method_value_v1.py \
  tests/landing_v2/test_motion.py tests/landing_v2/test_state_sources.py \
  tests/landing_v2/test_terminal_events.py "$stage_bench/test_analyze.py"
"$stage_python" -m pytest -q benchmarks/landing_v2/method_value_v1/test_analyze.py

"$stage_python" "$stage_bench/analyze.py" --raw "$stage_raw" --old-root "$stage_old" \
  --output "$stage_rebuild/raw" --plot
"$stage_python" "$stage_bench/analyze.py" --from-ledger "$stage_bench/episodes.jsonl.gz" \
  --old-ledger "$stage_bench/old_episodes.jsonl.gz" --output "$stage_rebuild/ledger" --plot
for stage_file in episodes.jsonl.gz old_episodes.jsonl.gz summary.json representatives.json \
  representative_trajectories.png run_evidence.json; do
  cmp "$stage_bench/$stage_file" "$stage_rebuild/raw/$stage_file" || exit 1
done
for stage_file in summary.json representatives.json representative_trajectories.png; do
  cmp "$stage_bench/$stage_file" "$stage_rebuild/ledger/$stage_file" || exit 1
done
```

仅复算统计时可省去第二条分析命令的 `--plot`，只需任务分支内的两个压缩账本。复算代表图需要索引记录的原始物理采样。图中标出各方法峰值点，浅绿色为 u020 首触窗口，虚线是 u020 卸载边界。权限切换后不画速度参考。
