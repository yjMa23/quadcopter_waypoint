# envelope_v1 执行记录

工作目录为 `/home/wlsea1/quadcopter_waypoint`。以下物理命令仅执行了一次，输出目录和日志均为本轮新建。本文件记录已执行命令。

## 定向测试与预登记

```bash
git switch -c feat/landing-v2-envelope-v1
mkdir outputs/landing_v2/envelope_v1
mkdir benchmarks/landing_v2/envelope_v1

env PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint \
  /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python \
  -m pytest -q tests/landing_v2/test_motion.py -k 'centered or frozen' \
  > outputs/landing_v2/envelope_v1/motion-red.log 2>&1

env PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint \
  /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python \
  -m pytest -q tests/landing_v2/test_motion.py tests/landing_v2/test_checkpoint_gui.py \
  > outputs/landing_v2/envelope_v1/targeted-tests.log 2>&1

env PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint \
  /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python \
  benchmarks/landing_v2/envelope_v1/prepare.py \
  > outputs/landing_v2/envelope_v1/prepare.log 2>&1

env PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint \
  /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python \
  -m pytest -q tests/landing_v2/test_motion.py tests/landing_v2/test_checkpoint_gui.py tests/landing_v2/test_envelope_v1.py \
  > outputs/landing_v2/envelope_v1/targeted-final.log 2>&1
```

RED 为 1 通过、1 预期失败，GREEN 为 18 通过，最后一次冻结前定向测试为 21 通过。预登记与运行源码提交为 `8a450dda61cb9bda6c8ea416ecb4f62117d4ece2`。

## 唯一物理运行

```bash
set -o noclobber
envelope_root=outputs/landing_v2/envelope_v1
test ! -e "$envelope_root/evaluation" || exit 1
git rev-parse HEAD > "$envelope_root/execution_commit.txt"
date --iso-8601=seconds > "$envelope_root/launch-start.txt"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
  PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint \
  ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab \
  /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python \
  scripts/landing/run.py --envelope-v1 --headless --device cpu --num-envs 1 \
  --profile combined_warm --state-source sensor_emulated --seed 4100 \
  --policy checkpoint --stage-mode learned --log-mode eval \
  --checkpoint outputs/landing_v2/support_load_ppo_v1/fixed/u020.pth \
  --output-dir "$envelope_root/evaluation" > "$envelope_root/run.log" 2>&1
envelope_exit=$?
date --iso-8601=seconds > "$envelope_root/launch-end.txt"
printf "%s\n" "$envelope_exit" > "$envelope_root/launch-exit.txt"
exit "$envelope_exit"
```

`--seed 4100` 和 `--profile combined_warm` 为 SDK 启动值，实际回合按 [plan.json](plan.json) 逐格公开复位。正式策略调用、动作执行、episode 判决和 gzip trace 均走原 `runner.evaluate`。诊断负例使用预登记的四维常量动作。

## 离线封账

```bash
gzip -n -c outputs/landing_v2/envelope_v1/geometry.json > benchmarks/landing_v2/envelope_v1/geometry.json.gz

env PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint \
  /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python \
  -m pytest -q tests/landing_v2/test_envelope_v1.py \
  > outputs/landing_v2/envelope_v1/output-isolation-red.log 2>&1

env PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint \
  /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python \
  -m pytest -q tests/landing_v2/test_motion.py tests/landing_v2/test_checkpoint_gui.py tests/landing_v2/test_envelope_v1.py \
  > outputs/landing_v2/envelope_v1/output-isolation-green.log 2>&1

env PYTHONNOUSERSITE=1 PYTHONPATH=.deps/physics-rate/site-packages:source/quadcopter_waypoint \
  /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python \
  benchmarks/landing_v2/envelope_v1/analyze.py
git diff --check
```

离线汇总首次拒绝了同名 profile 的跨面板路径，后续修正独立目录映射并完成封账。该过程只读原始物理结果。

启动 stdout/stderr、返回码、逐 policy step 的调用与返回账本、原始 trace、逐格 manifest 和全部测试日志位于 `outputs/landing_v2/envelope_v1/`。
