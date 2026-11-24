# PX4 native DDS RX-only qualification v1

Phase038 is a narrower, owner-executable evidence milestone: PX4 → Micro XRCE-DDS Agent → native ROS 2 subscriptions for vehicle status and timesync. It is not a retry or budget reset of phases035–037, does not promote rejected candidate `ff89c850e40b7419bc2f3437d463742274f9584f`, and makes no full-R3 or full-duplex claim. Those phases and all original negative evidence remain terminal. The phase036+037 ceiling remains exhausted at two attempts/six calls.

The default command is read-only:

```sh
python3 -B scripts/landing/px4_native_dds_rx_only_v1.py
```

It verifies the frozen artifacts, source identities, corrected non-underscore Python extension names, actual `px4-*` aliases, base generated topic plus utility suffix behavior, rootfs, and ROS setup. It creates no runtime target and starts no native process. Any mismatch is `BLOCKED` and runtime remains `NOT_RUN`.

Only after an independent ChatGPT review of the actual paths and code may the owner select `--execute`. Execution exclusively creates a fresh mode-0700 `native_dds_rx_only_v1` directory and refuses an existing target or report. One bubblewrap namespace unshares network and PID, has parent-death containment, read-only `/`, private proc/dev/tmp/shared memory, and only the evidence directory writable. Loopback and absence of external routes must be observed inside it; there is no host-network, serial, hardware, or fallback path.

The frozen PX4 startup contains exactly five lines: `set -e`, the domain 37 and DDS key settings, commander start, and UDP client start at `127.0.0.1:20235`. No rcS, SIH, dynamics, sensors, logger, actuators, arming, VehicleCommand, Offboard, listener, publisher, or TX path is permitted. The Agent uses only pinned Fast DDS 2.14/Fast CDR 2 libraries. ROS uses Humble plus the px4_msgs overlay, `ROS_DOMAIN_ID=37`, `rmw_fastrtps_cpp`, and no Agent loader path.

Qualification requires at least three callbacks on each frozen topic with positive, strictly increasing source and receive-monotonic timestamps, and every status disarmed. The report retains the observed hashes, commits and aliases, exact per-child commands, environments and working directories, module paths, namespace facts, and bounded per-child output. It records both return codes observed before cleanup and final return codes: Agent and PX4 must still be running when the observer succeeds, then every child must be terminated and reaped. One absolute 45-second limit includes cleanup; combined output is at most 262144 bytes, with no retry or grace after the cap. Any error, early exit, overflow, timeout, provenance mismatch, incomplete cleanup, or contradictory observation is `BLOCKED`. Raw JSON is atomic and non-overwriting.

The current owner runtime remains deliberately `NOT_RUN`; `FINAL_METHOD=NOT_COMPLETE`. Frozen u020, Decision B, 39D, the 28.2g airframe, and zero policy/RL/physics/training budgets remain unchanged. A later full-duplex milestone must independently satisfy the prior nonce and every prior gate; RX-only evidence cannot waive them.
