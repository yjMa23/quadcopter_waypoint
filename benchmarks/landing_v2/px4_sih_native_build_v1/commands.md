# Safe commands

Read the stable plan (safe for the offline worker):

```sh
/usr/bin/python3 -B scripts/landing/px4_sih_native_build_v1.py --plan
```

The owner alone may explicitly run the guarded build:

```sh
/usr/bin/python3 -B scripts/landing/px4_sih_native_build_v1.py --execute
```

The runner performs the equivalent bounded audit sequence only after its
preflight checks: `git remote get-url origin`, `git rev-parse HEAD`, clean
superproject status, pinned recursive `git submodule update`, aligned gitlink
status, recursive submodule worktree cleanliness, and build-only
`make px4_sitl_default`. It never invokes the SIH launch target.

Offline targeted verification:

```sh
/usr/bin/python3 -B -m unittest tests/landing_v2/test_px4_sih_native_build_v1.py
/usr/bin/python3 -B /home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/verifiers/check_px4_sih_native_build_v1.py .
git diff --check
git status --short
```
