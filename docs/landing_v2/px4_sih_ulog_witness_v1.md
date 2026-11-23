# PX4 SIH ULog retrospective witness v1

This read-only witness implements the ULog v1 framing and typed layout documented by the pinned PX4 v1.16 format documentation. It has no PX4, XRCE Agent, ROS2, simulation, network, hardware, training, or project-write dependency. Its reports always retain `qualification=NOT_QUALIFIED` and `final_method=NOT_COMPLETE`.

The owner-held authentic SIH log is exactly 6,617,148 bytes with SHA256 `7cffa4a30c2d5ae12a1279cd429d27edf407768465be10339f8a3d4cf220ca0c`. It is intentionally absent from this worker. The accepted prior candidate reached 75,808 records and then failed on a valid internal `_padding` field; the failure was not caused by a non-finite motor value at record 1413. Owner observations report 295 samples containing non-finite controls and 282 samples containing finite nonzero controls. These observations invalidate the prior blanket all-zero claim, but do not prove arming, thrust, or flight. After acceptance, the owner should verify the hash, invoke the parser once read-only on that exact regular file, and preserve the JSON report separately without modifying or caching the source. Authentic SIH log observations are not proof of real model response, flight, dynamics, takeoff, DDS, offboard behavior, deck contact, or physical-plant qualification.

Typed NaN and Inf motor controls are observations, not structural ULog errors. A sample containing any such value increments `nonfinite_samples` and permanently makes `motor_activity_exhaustive=false`; `nonzero_samples` counts only samples containing a finite nonzero control, including mixed arrays. The PX4 v1.16 `B` payload must contain at least its defined 40-byte prefix. Compatible trailing payload bytes are ignored.

PX4 v1.16 format declarations may place strictly numbered `uint8_t` or `char` `_padding` fields internally. Their bytes count toward nested and following-field offsets. A D record may omit only its top-level final padding field; internal padding, including padding final to a nested format, remains required.

The prior physical-model failure evidence remains unchanged: **28.2g**, **39D**, and **u020**. These values are original failure evidence, not corrected or superseded by this parser.

The final XRCE safety goal remains **BLOCKED and unaccepted after 2 attempts / 5 calls**. Its frozen checker treats a greater-than-256 KiB zero-exit mocked capture as successful despite the required fail-closed overflow behavior; this work grants no Agent permission and makes no additional attempt. The frozen 39D/u020/28.2g/DecisionB evidence is unchanged. Base `413672c0` is unaccepted development source, not a promoted research baseline, and this correction grants no research-evidence qualification. Current research disposition remains R3 PARTIAL, R5 FAIL_CURRENT_FROZEN_POLICY, R2 BLOCKED_DATA, R8 BLOCKED_REQUIREMENTS, and `final_method=NOT_COMPLETE` permanently.

Usage is limited to one explicit local input:

```text
python3 -B scripts/landing/px4_sih_ulog_witness_v1.py --input /absolute/path/to/pinned.ulg
```

A PASS means only that the bounded byte stream has supported ULog v1 structure and typed timestamps. Corruption, truncation, reversed timestamps, unknown incompatibility flags, ambiguous layouts, stale IDs, and limits fail closed. No PASS is a flight or dynamic certification.
