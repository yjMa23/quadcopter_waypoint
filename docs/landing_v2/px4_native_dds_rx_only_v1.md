# PX4 native DDS RX-only qualification v1

Phase039 is a targeted provenance and lifecycle correction on the unaccepted phase038 development SHA `b00ae4c`; it does not resume phase038, reset its two-attempt/five-call budget, promote that SHA, or change the last accepted `bfdd115`. The frozen Decision B/u020/39D/28.2g choices, historical negatives, research budgets, five startup lines, and all original full-duplex gates remain unchanged.

Phase038 is a narrower, owner-executable evidence milestone: PX4 → Micro XRCE-DDS Agent → native ROS 2 subscriptions for vehicle status and timesync. It is not a retry or budget reset of phases035–037, does not promote rejected candidate `ff89c850e40b7419bc2f3437d463742274f9584f`, and makes no full-R3 or full-duplex claim. Those phases and all original negative evidence remain terminal. The phase036+037 ceiling remains exhausted at two attempts/six calls.

The default command is read-only:

```sh
python3 -B scripts/landing/px4_native_dds_rx_only_v1.py
```

It verifies the frozen artifacts, source identities, actual `px4-*` aliases, base generated topic plus utility suffix behavior, rootfs, and ROS setup. It then sources the actual clean Humble and px4_msgs overlay environment, removes Agent library paths, and performs an import-only probe without initializing rclpy or creating a node. The probe calls `rosidl_generator_py.import_type_support('px4_msgs')`; acceptance requires returned name `_px4_msgs_support`, its exact resolved file and SHA-256, exact rclpy/px4_msgs paths, both message metaclass import hooks and loaded `_TYPE_SUPPORT`, `rmw_fastrtps_cpp`, `VehicleStatus.MESSAGE_VERSION == 1`, `ARMING_STATE_DISARMED == 1`, no TimesyncStatus message version, and the exact mapped Humble Fast DDS/Fast CDR libraries from `/proc/self/maps`. Missing sandbox dependencies are `BLOCKED`; no approximate hand-built path list is accepted.

Only after an independent ChatGPT review of the actual paths and code may the owner select `--execute`. Execution exclusively creates a fresh mode-0700 `native_dds_rx_only_v1` directory and refuses an existing target or report. One bubblewrap namespace unshares network and PID, has parent-death containment, read-only `/`, private proc/dev/tmp/shared memory, and only the evidence directory writable. Loopback and absence of external routes must be observed inside it; there is no host-network, serial, hardware, or fallback path.

The frozen PX4 startup contains exactly five lines: `set -e`, the domain 37 and DDS key settings, commander start, and UDP client start at `127.0.0.1:20235`. No rcS, SIH, dynamics, sensors, logger, actuators, arming, VehicleCommand, Offboard, listener, publisher, or TX path is permitted. The Agent uses only pinned Fast DDS 2.14/Fast CDR 2 libraries. ROS uses Humble plus the px4_msgs overlay, `ROS_DOMAIN_ID=37`, `rmw_fastrtps_cpp`, and no Agent loader path.

Qualification requires at least three callbacks on each frozen topic with positive, strictly increasing source and receive-monotonic timestamps, and every status disarmed. The observer records its application-publisher inventory before subscription, during observation, and at shutdown. Only three empty inventories plus absence of publication APIs establish zero application TX; DDS discovery protocol traffic is explicitly distinct and is not a control or other application publication. The report retains all raw provenance, hashes, commits, aliases, commands, sourced environments, working directories, namespace facts, and bounded per-child output. Fixture-compatible phase038 checking remains offline-only and cannot imply native qualification.

One shared absolute 45-second deadline covers startup checks, private-namespace launch, each `ip` command, observation, report generation, TERM/KILL cleanup, outer namespace cleanup, and reaping. Cleanup time is reserved; all output and waits are bounded, including TERM-ignoring harmless children. Missing inner evidence, incomplete inner or outer cleanup, elapsed/output overrun, or any provenance mismatch is `BLOCKED`. Network changes occur only after private namespace entry; there is no direct inside-runtime host bypass. Raw JSON is atomic and non-overwriting.

The worker runs offline tests only. An owner native run is allowed only after independent code and import-preflight qualification. The current owner runtime remains deliberately `NOT_RUN`; `FINAL_METHOD=NOT_COMPLETE`. A later full-duplex milestone must independently satisfy the prior nonce and every prior gate; RX-only evidence cannot waive them.
