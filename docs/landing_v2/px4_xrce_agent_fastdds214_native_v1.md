# PX4 XRCE Agent Fast-DDS 2.14 offline native build v1

This owner runner prepares a DDS-enabled Micro XRCE-DDS Agent installation. It does not qualify DDS runtime behavior and does not change the previously recorded BLOCKED result. Phase034 fixed-artifact evidence authorizes only this subsequent owner build.

Run the read-only preflight from the accepted repository:

```sh
/usr/bin/python3 -B scripts/landing/px4_xrce_agent_fastdds214_native_v1.py --preflight --repo .
```

Only the owner may explicitly start the build:

```sh
/usr/bin/python3 -B scripts/landing/px4_xrce_agent_fastdds214_native_v1.py --execute --repo .
```

The fixed base is `.dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1`. Source is `BASE/source`; output is the ignored `BASE/agent_fastdds214_native/{build,install}`. Preflight performs no writes and rejects missing isolation/tools, unsafe or non-empty output, an existing report, source identity drift, wrong hashes or symlink targets, and any `libfastcdr.so.1`.

The source identity is upstream v2.4.3 at commit `73622810d984349b80bbac0ef55fc0b694d62222`. Dependencies are the audited Fast-CDR 2.2.0, Fast-DDS 2.14.5, its installed CMake config/target files, and foonathan-memory archive, all checked against their frozen SHA-256 pins before execution.

Every configure/build/install stage runs through network-disabled bubblewrap with source and dependencies inherited read-only and only build/install bind-mounted writable. The aggregate budget is 1800 seconds, parallelism is 2, and combined output is capped at 262144 bytes per invocation. There is no host-build fallback or budget reset.

After installation, the real cache must resolve the three explicit package directories. The official `MicroXRCEAgent` executable and installed Agent shared library are independently hashed and inspected with `readelf`; the library must require Fast-DDS 2.14 and Fast-CDR2 and must not require Fast-CDR1. A fresh atomic report records evidence, exceptions, and bounded excerpts. PASS means software installation only: `qualification=NOT_QUALIFIED`, no runtime claim, and `FINAL_METHOD=NOT_COMPLETE`.

Workers must not execute the native build, downloads, DDS, flight, arm, policy, physics, or training. Validation is limited to offline unit tests and the frozen checker. The campaign constraints remain 28.2g, 39D, Decision B, and FINAL_METHOD NOT_COMPLETE.
