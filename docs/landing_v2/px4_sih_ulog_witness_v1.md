# PX4 SIH ULog retrospective witness v1

This read-only witness implements the ULog v1 framing and typed layout documented by the pinned PX4 v1.16 format documentation. It has no PX4, XRCE Agent, ROS2, simulation, network, hardware, training, or project-write dependency. Its reports always retain `qualification=NOT_QUALIFIED` and `final_method=NOT_COMPLETE`.

The owner-held authentic SIH log is exactly 6,617,148 bytes with SHA256 `7cffa4a30c2d5ae12a1279cd429d27edf407768465be10339f8a3d4cf220ca0c`. It is intentionally absent from this worker. After acceptance, the owner should verify that hash, invoke the parser once read-only on that exact regular file, and preserve the JSON report separately without modifying or caching the source. Authentic SIH log observations are not proof of real model response, flight, dynamics, takeoff, DDS, offboard behavior, deck contact, or physical-plant qualification.

The prior physical-model failure evidence remains unchanged: **28.2g**, **39D**, and **u020**. These values are original failure evidence, not corrected or superseded by this parser.

The final XRCE safety goal remains **BLOCKED and unaccepted after 2 attempts / 5 calls**. Its frozen checker treats a greater-than-256 KiB zero-exit mocked capture as successful despite the required fail-closed overflow behavior; this work grants no Agent permission and makes no additional attempt. Current research disposition remains R3 PARTIAL, R5 FAIL_CURRENT_FROZEN_POLICY, R2 BLOCKED_DATA, R8 BLOCKED_REQUIREMENTS, and FINAL_METHOD NOT_COMPLETE.

Usage is limited to one explicit local input:

```text
python3 -B scripts/landing/px4_sih_ulog_witness_v1.py --input /absolute/path/to/pinned.ulg
```

A PASS means only that the bounded byte stream has supported ULog v1 structure and typed timestamps. Corruption, truncation, reversed timestamps, unknown incompatibility flags, ambiguous layouts, stale IDs, and limits fail closed. No PASS is a flight or dynamic certification.
