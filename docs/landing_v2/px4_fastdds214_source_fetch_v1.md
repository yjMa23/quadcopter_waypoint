# Pinned Fast-DDS v2.14.5 owner-side source acquisition

This source-only runner pins the official
`https://github.com/eProsima/Fast-DDS.git` tag `v2.14.5` to commit
`ebcb5c05e9da9e262041e8616bbaff61ab40a296`. Its exact isolated root is
`.dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1/fastdds214_source`.
Source acquisition alone is not a native build or DDS execution. R3 is `NOT_RUN`, and
`FINAL_METHOD=NOT_COMPLETE`.

Owner inspection of the Agent v2.4.3 CMake configuration established that its Fast-DDS
middleware and `fastrtps` link path require `UAGENT_FAST_PROFILE=ON`. Phase029 explicitly
disabled that profile and was `BLOCKED` because of the reported safety issues; this work is
a distinct dependency prerequisite, not a retry. ROS Humble's
`libfastrtps.so.2.6.11` has `DT_NEEDED libfastcdr.so.1`, so it cannot be assumed qualified
with pinned Fast-CDR2. The owner must audit the pinned Fast-DDS dependency set before
planning any offline build.

The default invocation, `python3 -B scripts/landing/px4_fastdds214_source_fetch_v1.py`,
performs only a read-only preflight. The reviewed owner-side `--execute` path preserves the
accepted runner's ownership, directory-handle, no-follow, symlink, packed-ref, replacement-ref,
resource-limit, identity, and provenance checks. It preserves failures and partial source for
inspection and never resets, cleans, or deletes them.

This worker does not run real acquisition, fetch, submodules, CMake, a native build, Agent,
PX4, or DDS. It performs no policy inference, episodes, physics sampling, or training. The
owner may later run only the reviewed pinned source acquisition, using a fresh root and the
existing allowed capabilities. The owner must then audit Fast-DDS dependencies before
planning a separate offline build. Existing failed Agent build artifacts and provenance must
be preserved. No permission relaxation is authorized.

Offline verification used
`PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B tests/landing_v2/test_px4_fastdds214_source_fetch_v1.py`:
`Ran 29 tests` and `OK`. These tests use local fakes and do not perform source acquisition
or network access.

The acquisition result remains unqualified and incomplete: `NOT_RUN` and
`FINAL_METHOD=NOT_COMPLETE`.
