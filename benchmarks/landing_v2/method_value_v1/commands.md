# method_value_v1 复算与重现

工作目录为 `/home/wlsea1/quadcopter_waypoint-method-value`，执行前物理代码、配置和启动器均与首帧修复资格版本一致。执行的命令参数、分组、种子、资产和配置散列保存在 [预登记清单](manifest.json)。实际提交、解释器、IsaacLab 来源、严格加载结果、开始及结束时刻和逐格原始文件散列保存在 [运行证据](run_evidence.json)。

## 定向检查与复算

```bash
method_python=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
method_bench=benchmarks/landing_v2/method_value_v1
method_raw=outputs/landing_v2/method_value_v1/evaluation
method_imports=/home/wlsea1/quadcopter_waypoint/.deps/physics-rate/site-packages:source/quadcopter_waypoint

env PYTHONNOUSERSITE=1 PYTHONPATH="$method_imports" "$method_python" -m pytest -q \
  tests/landing_v2/test_method_value_v1.py tests/landing_v2/test_motion.py \
  tests/landing_v2/test_state_sources.py tests/landing_v2/test_checkpoint_gui.py \
  tests/landing_v2/test_envelope_v1.py tests/landing_v2/test_terminal_events.py \
  "$method_bench/test_analyze.py"

method_rebuild=$(mktemp -d)
"$method_python" "$method_bench/analyze.py" --raw "$method_raw" --output "$method_rebuild/raw"
"$method_python" "$method_bench/analyze.py" --from-ledger "$method_bench/episodes.jsonl.gz" \
  --output "$method_rebuild/ledger"
cmp "$method_bench/episodes.jsonl.gz" "$method_rebuild/raw/episodes.jsonl.gz"
cmp "$method_bench/run_evidence.json" "$method_rebuild/raw/run_evidence.json"
cmp "$method_bench/summary.json" "$method_rebuild/raw/summary.json"
cmp "$method_bench/summary.json" "$method_rebuild/ledger/summary.json"
env PYTHONNOUSERSITE=1 "$method_python" "$method_bench/plot_failure.py" \
  "$method_bench/episodes.jsonl.gz" "$method_rebuild/first_failure.png"
cmp "$method_bench/first_failure.png" "$method_rebuild/first_failure.png"
```

原始 trace 的 `step` 从 0 起。账本的 `trace_step_start` 含首行，`trace_step_stop` 为排除的末行。每行含一次公开动作、因果观测、reward 和四个已解算采样。账本包括完整原始终结行、场景指纹和推导指标。 [逐回合账本](episodes.jsonl.gz) · [配对汇总及失败索引](summary.json)

## 物理执行命令

在包含已提交清单和启动脚本的干净隔离工作树，以新结果目录为前提。两份检查点均从清单中的绝对路径只读加载。已执行面板的日期、工作树和物理输出以运行证据为准。

```bash
python3 - <<'PY'
from datetime import datetime
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

manifest = json.loads(Path("benchmarks/landing_v2/method_value_v1/manifest.json").read_text())
parent = Path(manifest["output"]).parent
parent.mkdir(parents=True, exist_ok=True)
assert not Path(manifest["output"]).exists()
timezone = ZoneInfo("Asia/Hong_Kong")
with (parent / "launch.jsonl").open("x", buffering=1) as launch, (parent / "run.log").open("xb") as log:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    print(json.dumps(dict(event="start", at=datetime.now(timezone).isoformat(), source_commit=head,
                          command=manifest["command"])), file=launch)
    result = subprocess.run(manifest["command"], stdout=log, stderr=subprocess.STDOUT)
    print(json.dumps(dict(event="exit", at=datetime.now(timezone).isoformat(),
                          returncode=result.returncode)), file=launch)
    raise SystemExit(result.returncode)
PY
```
