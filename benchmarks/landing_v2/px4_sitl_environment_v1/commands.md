# Reproduction commands

Run from the candidate repository root. The report command performs only local read-only inspection except for its explicit output file.

```sh
/usr/bin/python3 -B scripts/landing/px4_sitl_environment_v1.py --output benchmarks/landing_v2/px4_sitl_environment_v1/preflight.json
/usr/bin/python3 -B -m unittest tests.landing_v2.test_px4_sitl_environment_v1
/usr/bin/python3 -B /home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/verifiers/check_px4_sitl_environment_v1.py .
```

The next owner-side phase is a bounded checkout/build, DDS transport smoke test, genuine PX4 telemetry check, and SITL step/dropout/terminal readback. These actions were not run by this preflight.
