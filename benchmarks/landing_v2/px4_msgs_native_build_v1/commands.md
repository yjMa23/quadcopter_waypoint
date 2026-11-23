# Owner commands

Offline plan inspection (safe for the worker):

```sh
/usr/bin/python3 -B scripts/landing/px4_msgs_native_build_v1.py --plan --work-root /home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/native_builds/px4_msgs_v1
```

Owner-only explicit execution, after acceptance and network authorization:

```sh
/usr/bin/python3 -B scripts/landing/px4_msgs_native_build_v1.py --execute --work-root /home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/native_builds/px4_msgs_v1
```

The runner uses bounded `git clone` and `git rev-parse`, then the exact Humble `colcon build` command. Inspect `native_build_report.json`, its observed commit, phase exit codes/logs, and `install/px4_msgs/share/px4_msgs/package.sh`. A missing dependency, wrong SHA, timeout, failed command, or missing artifact is not PASS. This does not qualify PX4, Agent, DDS, SIH, or flight.
