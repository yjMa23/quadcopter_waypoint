# Otter 运动来源诊断复算

在隔离工作树根目录运行。复算使用归档文件，无需启动 Kit 或重新下载。

```bash
cd /home/wlsea1/quadcopter_waypoint-vessel-motion-source-v1
vessel_python=/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python
vessel_bench=benchmarks/landing_v2/vessel_motion_source_v1
export OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export PYTHONPATH=/home/wlsea1/quadcopter_waypoint/.deps/physics-rate/site-packages:source/quadcopter_waypoint
export ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab
```

## 从归档复算

```bash
vessel_check=$(mktemp -d)
"$vessel_python" scripts/landing/vessel_motion_registration.py prepare --output-dir "$vessel_check"
"$vessel_python" scripts/landing/vessel_motion_source_checks.py --static-translation-z-m 0 --output-dir "$vessel_check"
"$vessel_python" scripts/landing/vessel_motion_source_v1.py rebuild --report-dir "$vessel_check"
"$vessel_python" scripts/landing/vessel_motion_diagnostic_report.py --output-dir "$vessel_check"
for artifact in scenarios.json slots.csv numerical_validation.json vessel_motion.png \
  qualification.json attempt_ledger.json summary.json formal_comparison.png; do
  cmp "$vessel_bench/$artifact" "$vessel_check/$artifact" || exit 1
done
diff -qr "$vessel_bench/inputs" "$vessel_check/inputs"
```

## 定向测试

```bash
"$vessel_python" -m pytest -q tests/landing_v2 \
  --ignore=tests/landing_v2/test_training.py \
  --ignore=tests/landing_v2/test_support_load_ppo.py \
  tests/test_deck_kinematic_motion.py tests/test_sea_state_motion.py \
  tests/test_sea_state_profiles.py tests/test_sea_state_task_contract.py
```

## 已登记的物理执行

以下命令记录运行入口。首次在 `41573bc` 上执行 freeze，经 `65f54f6` 提交原登记，再启动资格检查。因 Kit gzip 归档截断，保存原工件及其耗费，修订源码为 `b3c2777`，以同一组探针重新 freeze 并提交 `9c87f06`。正式诊断在复验通过后启动。已启动的阶段以原始账本为准，并拒绝重复启动。 [原登记](initial_manifest.json) · [技术停机](qualification_export_stop.json) · [正式登记](manifest.json)

```bash
"$vessel_python" scripts/landing/vessel_motion_registration.py freeze --source-commit "$(git rev-parse HEAD)"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 \
  "$vessel_python" scripts/landing/vessel_motion_source_v1.py run qualification
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY PYTHONUNBUFFERED=1 \
  "$vessel_python" scripts/landing/vessel_motion_source_v1.py run formal
```

离线复核使用每次求解的原生采样、原始 runner trace、冻结登记和方法身份。复算命令核对输入散列、预算、先后时序以及严格配对指纹。
