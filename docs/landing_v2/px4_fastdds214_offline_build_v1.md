# Fast-DDS 2.14.5 offline native build boundary

This owner tool only configures, builds, and installs the already acquired official Fast-DDS
source. The source identity is `https://github.com/eProsima/Fast-DDS.git`, tag `v2.14.5`, exact
commit `ebcb5c05e9da9e262041e8616bbaff61ab40a296`. It performs no fetch, checkout, reset,
submodule operation, deletion, or system installation.

The default command is a read-only preflight and creates no directories or report:

```sh
/usr/bin/python3 -B scripts/landing/px4_fastdds214_offline_build_v1.py --repo "$PWD"
```

Only the owner may explicitly start the native work:

```sh
/usr/bin/python3 -B scripts/landing/px4_fastdds214_offline_build_v1.py --execute --repo "$PWD"
```

The worker does not run that command. Output is restricted to the fresh sibling
`.dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1/fastdds214_native`; an existing
nonempty, linked, special, or foreign-owned path stops execution. The source remains read-only.
Every configure/build/install command uses bwrap with a new network namespace, a read-only `/`,
and only the build and install directories writable. Isolation failure has no fallback. There
are two build jobs, a cumulative 1800 second limit, and a 256 KiB output limit per stage.

The pinned Fast-CDR2 installed library SHA256 is
`8b5233f181add5da2dd18641abee4f061377d01e78ca05d93706e67c54e6576b`. The ROS Humble
foonathan_memory 0.7.1 static archive SHA256 is
`a9e5c28025f00c22a1295f128f5e31629f9d1587033c5707686cc13f43d491c5`. System Asio 1.18.1,
TinyXML2 9.0.0, OpenSSL, and sqlite3 are required. ROS Fast-DDS 2.6.11 and fastcdr1 are not
dependencies. `THIRDPARTY=OFF` and `THIRDPARTY_UPDATE=OFF` prevent the audited CMake helper
from running `git submodule update`; FetchContent is disconnected. Normal middleware is retained:
the previous incorrect `UAGENT_FAST_PROFILE` disable is not used.

After installation the report records capped stage evidence, actual CMake cache dependency
resolutions for all six audited dependencies (missing, non-system, or mismatched entries stop
the build), the regular libfastrtps SHA256, and readelf proof that `libfastcdr.so.2`—never
`libfastcdr.so.1`—is in DT_NEEDED. A successful software install is not runtime qualification.

Current status is `NOT_RUN`; `FINAL_METHOD=NOT_COMPLETE`. R3/R7 native Agent/DDS/SITL remain
unresolved. No inference, physics, training, episodes, hardware access, permission relaxation,
merge, or push is performed.
