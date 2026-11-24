# PX4 native DDS RX-only qualification v1

Phase040 is real-API admission work on unaccepted development input `789411ea8040058b6ae85787dc3dedce1e356469`. Terminal `BLOCKED` phase039 (two attempts/five calls) is neither resumed nor reset, and last accepted remains `bfdd115`. The frozen Decision B/u020/39D/28.2g choices, historical negatives, zero research budgets, five startup lines, and all original full-duplex gates remain unchanged.

Phase038 is a narrower, owner-executable evidence milestone: PX4 → Micro XRCE-DDS Agent → native ROS 2 subscriptions for vehicle status and timesync. It is not a retry or budget reset of phases035–037, does not promote rejected candidate `ff89c850e40b7419bc2f3437d463742274f9584f`, and makes no full-R3 or full-duplex claim. Those phases and all original negative evidence remain terminal. The phase036+037 ceiling remains exhausted at two attempts/six calls.

The default command is read-only:

```sh
python3 -B scripts/landing/px4_native_dds_rx_only_v1.py
```

It verifies the frozen artifacts, source identities, actual `px4-*` aliases, base generated topic plus utility suffix behavior, rootfs, and ROS setup. It sources exact Humble and px4_msgs setups from a clean allowlisted environment, excluding inherited credentials, proxies, Agent libraries and unrelated variables, and records only relevant loader/domain provenance. The shared import-only probe calls `rosidl_generator_py.import_type_support('px4_msgs')` and the actual Humble binding `rclpy_implementation.rclpy_get_rmw_implementation_identifier()`. Strict native acceptance requires `_px4_msgs_support`, exact paths/SHA/constants/type-support state, `rmw_fastrtps_cpp`, and exactly the sorted mapped list Fast CDR then Fast DDS. The older validator remains solely for the frozen phase038/039 fixture and cannot qualify phase040.

Only after independent owner qualification may the owner select `--execute`; the worker never runs the node/native target. Execution creates a fresh mode-0700 evidence directory. Bubblewrap uses `--unshare-net`, `--unshare-pid`, supported `--as-pid-1`, and `--die-with-parent`, with read-only `/` and only the evidence directory writable. PID 1 performs bounded TERM/KILL and reap; incomplete descendant cleanup fails closed. There is no fallback, direct-host bypass, relaxed right, hardware, actuation, physics, or external network path.

The frozen PX4 startup contains exactly five lines: `set -e`, the domain 37 and DDS key settings, commander start, and UDP client start at `127.0.0.1:20235`. No rcS, SIH, dynamics, sensors, logger, actuators, arming, VehicleCommand, Offboard, listener, publisher, or TX path is permitted. The Agent uses only pinned Fast DDS 2.14/Fast CDR 2 libraries. ROS uses Humble plus the px4_msgs overlay, `ROS_DOMAIN_ID=37`, `rmw_fastrtps_cpp`, and no Agent loader path.

Qualification uses low-level `rclpy_implementation.Node`, `Subscription`, and `WaitSet`; it creates no high-level Node, publisher, service, or control TX. Native graph inspection must show an empty self-publisher inventory before/during/end. DDS discovery traffic remains distinct from application publication. At least three genuine samples on both topics must have positive strictly increasing source and receive timestamps, with every status disarmed. Inner and outer decisions route only through the strict native evidence validator; legacy fixtures are rejected even when accepted by the frozen offline API.

One shared absolute 45-second deadline covers preflight, setup, both layers, reporting, cleanup and reaping; cumulative output is capped at 256 KiB and waits are bounded. A final deadline crossing removes any already-linked qualified report, retaining only safe failure state. Missing samples/evidence, early completion, provenance mismatch, or incomplete child/descendant cleanup is `BLOCKED`. If this RX task fails, the coordinator must perform feasibility review before any further RX software correction; it is not automatically repeated.

The worker runs offline tests only. An owner native run is allowed only after independent code and import-preflight qualification. The current owner runtime remains deliberately `NOT_RUN`; `FINAL_METHOD=NOT_COMPLETE`. A later full-duplex milestone must independently satisfy the prior nonce and every prior gate; RX-only evidence cannot waive them.
