# reset_consistency_v1 执行记录

工作目录为 `/home/wlsea1/quadcopter_waypoint-reset-first-frame`。登记与旧版探针在生产源码仍为 `6db68bf` 时执行。修复后的探针和名义回归均执行 `d163712`。旧版探针退出码为 0，门槛检查返回 `passed: false`，确认实验完整执行并复现缺陷。

## 隔离、登记和定向测试

```bash
git worktree add -b fix/landing-v2-reset-first-frame \
  /home/wlsea1/quadcopter_waypoint-reset-first-frame 6db68bf
cd /home/wlsea1/quadcopter_waypoint-reset-first-frame
reset_python=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
reset_path=/home/wlsea1/quadcopter_waypoint/.deps/physics-rate/site-packages:source/quadcopter_waypoint
reset_bench=benchmarks/landing_v2/reset_consistency_v1
reset_output=outputs/landing_v2/reset_consistency_v1
mkdir -p "$reset_bench" "$reset_output"
python3 "$reset_bench/prepare_reset.py"

env PYTHONNOUSERSITE=1 PYTHONPATH="$reset_path" "$reset_python" -m pytest -q \
  tests/landing_v2/test_geometry.py tests/landing_v2/test_lifecycle.py \
  tests/landing_v2/test_motion.py tests/landing_v2/test_state_sources.py \
  tests/landing_v2/test_checkpoint_gui.py tests/landing_v2/test_envelope_v1.py \
  tests/landing_v2/test_terminal_events.py
```

定向测试在旧版及修复版各执行一次，均为 50 通过。隔离工作树的基线全目录探测为 117 通过、2 跳过、9 失败，包含未带入工作树的训练 checkpoint 和已有的 `envelope_v1` mock 参数缺失。保留基线和定向结果各自的口径。登记脚本预检先遇到归档中未完整关闭的原始 trace，再排查候选普通数字与散列片段的重合。最终以登记、配置、回合表和日志审计固定 52100–52131，均发生在首个物理任务前。

## 实际物理执行

下列命令记录各次进程的通用参数。`run_reset` 在本轮输出目录以互斥创建方式写入每次启动日志。重现旧版时可从 `6db68bf` 新工作树复制本目录的 `execute.py` 与 `manifest.json`，再使用同一启动参数和新的证据目录。为复现原执行顺序，应在运行两个旧版会话后应用 `d163712` 中的生产代码修复。

```bash
run_reset() {
  (
    set -o noclobber
    env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
      PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONPATH="$reset_path" \
      ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab \
      "$reset_python" "$reset_bench/execute.py" --session "$1" \
      --headless --device cpu --num-envs "$2" --profile combined_warm \
      --state-source sensor_emulated --seed 4100 --output-dir "$reset_output/$1" \
      > "$reset_output/$1.log" 2>&1
  )
}

# 6db68bf production source
run_reset before_n1 1
run_reset before_n16 16

# d163712 production source
run_reset after_n1 1
run_reset after_n16 16
jq -e -s 'length == 4 and ([.[].run_completed] | all)
  and [.[].passed] == [false,false,true,true]
  and ([.[].frozen_before] | unique | length == 1)' \
  "$reset_output"/{before_n1,before_n16,after_n1,after_n16}/summary.json
run_reset nominal 1
```

名义进程串行调用原 `runner.evaluate` 八次，每个 profile 的旧种子和新种子各一组，每组 8 次。实际回合种子以登记和 admission 为准。原始 gzip trace、每组 runner manifest、每组 episodes 和进程日志留在 `$reset_output`。提交的 [账本](ledger.jsonl.gz)、[逐回合结果](episodes.json) 和 [成功物理样本](success_chain.jsonl.gz) 可脱离原始日志查阅。

## 离线封账

```bash
env PYTHONNOUSERSITE=1 PYTHONPATH="$reset_path" "$reset_python" "$reset_bench/reconcile.py"
git diff --check
```
