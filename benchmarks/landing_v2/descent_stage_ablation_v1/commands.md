# 消融执行与离线复算

```bash
cd /home/wlsea1/quadcopter_waypoint-descent-stage-ablation-v1
ablation_python=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
ablation_bench=benchmarks/landing_v2/descent_stage_ablation_v1
export OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export PYTHONPATH=/home/wlsea1/quadcopter_waypoint/.deps/physics-rate/site-packages:source/quadcopter_waypoint
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
```

## 离线复算

从冻结历史与新原始账本复算，不启动 Kit。资格复算核对公开调用、独立 post-solve 回调、原生状态、传感因果时序、方法映射和配对指纹。

```bash
ablation_check=$(mktemp -d)
"$ablation_python" scripts/landing/descent_stage_ablation_offline.py --output-dir "$ablation_check"
"$ablation_python" scripts/landing/descent_stage_ablation_v1.py rebuild --report-dir "$ablation_check"
"$ablation_python" scripts/landing/descent_stage_ablation_report.py --report-dir "$ablation_check"
for artifact in offline_decomposition.json offline_62003.png qualification.json summary.json \
  development_comparison.png independent_comparison.png development_mechanism.png; do
  cmp "$ablation_bench/$artifact" "$ablation_check/$artifact" || exit 1
done
```

## 已登记的执行

冻结操作绑定定向验证、离线前提、执行源码、波列哈希、方法顺序和输出目录。两个仿真命令各启动一个进程，第二个要求开发段通过技术验证。保留的目录用于复算。

```bash
"$ablation_python" scripts/landing/sea_deck_gap_v1.py directed --record "$ablation_bench/directed.json"
"$ablation_python" scripts/landing/descent_stage_ablation_v1.py freeze --directed "$ablation_bench/directed.json"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 \
  "$ablation_python" scripts/landing/descent_stage_ablation_v1.py run development
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 \
  "$ablation_python" scripts/landing/descent_stage_ablation_v1.py run independent
```

每个 `recorded/<phase>/events.jsonl` 包含准入、方法身份、共同运行合同、物理解算计数、公开调用及终止事件。每个 `samples.jsonl.gz` 保留 100 Hz 原生状态、接触缓存审计、估计所用数据包、控制历史与参考。每个槽位的 `trace.jsonl.gz` 保留公开动作及对应四次求解。启动日志所在目录为本工作树的 `outputs/landing_v2/descent_stage_ablation_v1/`。 [冻结登记](manifest.json) · [完整资格](qualification.json) · [结果](summary.json)
