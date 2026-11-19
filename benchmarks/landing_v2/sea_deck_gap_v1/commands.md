# 执行与复算

以下命令在本轮独立工作树执行。

```bash
cd /home/wlsea1/quadcopter_waypoint-sea-deck-gap-v1
sea_python=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
sea_bench=benchmarks/landing_v2/sea_deck_gap_v1
sea_raw=outputs/landing_v2/sea_deck_gap_v1
export OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export PYTHONPATH=/home/wlsea1/quadcopter_waypoint/.deps/physics-rate/site-packages:source/quadcopter_waypoint
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
```

## 定向检查和账本复算

全程离线。资格记录和原始完成标记保存在 `recorded/qualification`。正式阶段无启动记录，汇总会列出未生成的正式账本和完成标记。轨迹摘录包含每条对照曲线的前 8 个 100 Hz 样本。

```bash
sea_rebuild=$(mktemp -d)
"$sea_python" scripts/landing/sea_deck_gap_v1.py directed --record "$sea_rebuild/directed_tests.json"
"$sea_python" scripts/landing/sea_deck_gap_v1.py rebuild \
  --output-dir "$sea_bench/recorded" --report-dir "$sea_rebuild"
"$sea_python" "$sea_bench/analyze_startup.py" --output "$sea_rebuild"
for file in summary.json diagnostic.png startup_comparison.json startup.png; do
  cmp "$sea_bench/$file" "$sea_rebuild/$file" || exit 1
done
```

## 原生资格、锚点和正式执行

下面第一条是本轮实际使用的资格与锚点命令。输出目录中的资格阶段只能写入一次。资格失败，本轮的正式命令未启动 Kit。第二条是预登记的正式入口，在现有证据上会拒绝启动。核查已经保存的证据使用上面的离线命令。

```bash
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 \
  "$sea_python" scripts/landing/sea_deck_gap_v1.py qualification --output-dir "$sea_raw"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 \
  "$sea_python" scripts/landing/sea_deck_gap_v1.py formal --output-dir "$sea_raw"
```

完整的 Kit 日志和所有已运行槽位的 100 Hz 轨迹位于工作树内 `outputs/landing_v2/sea_deck_gap_v1/qualification/`。路径、字节数和 SHA-256 见 [轨迹索引与摘录](recorded/startup_samples.json)。原始账本 SHA-256 为 `31f0019caf60a5cd7849f017a87ed60e9e4820970075adce164fa203cc3b8e29`。压缩账本和关键证据的文件散列见 [资格清单](qualification.json)。

重新建立登记需要按 [目标](goal.md) 对授权轮次确认预算和资格。当前的登记、波列、容差及源文件散列见 [manifest](manifest.json)。
