# Pinned PX4 v1.16.0 native build

This runner is an owner-side firmware build prerequisite, not a worker-side
experiment. The candidate worker may inspect `--plan` and run offline tests,
but must not use `--execute`, access the network, clone dependencies, build,
launch SIH, publish ROS/DDS data, or arm hardware. Only the owner may choose to
execute the fixed ignored leaf.

The source is frozen to the official
`https://github.com/PX4/PX4-Autopilot.git` tag `v1.16.0`, peeled commit
`6ea3539157ca358c70a515878b77077af7d4611d`. Git subprocesses ignore global and
system Git configuration and disable terminal prompts. The raw local `origin`
URL, HEAD, and clean
superproject worktree are checked before recursive submodule acquisition.
Submodules must exactly match the superproject's pinned gitlinks and every
recursive submodule worktree must be clean. The only build is
`make px4_sitl_default`; it does not start a
simulator. The later official SIH procedure is documented at
https://docs.px4.io/v1.16/en/sim_sih/index but is deliberately not run here.

The runner fails closed. Missing tools, disk or memory, clone/network/SSL
errors, timeouts, a mismatched repository/HEAD, and a dirty superproject are
`BLOCKED`. Misaligned gitlinks, dirty submodules, build failure, and a missing
or non-executable artifact are `FAIL`. Only a real
executable `build/px4_sitl_default/bin/px4` after all preceding checks qualifies
`native_px4_binary=PASS`. Audit JSON records prerequisites, repository URL,
HEAD, superproject status, recursive submodule status, and full bounded command
results under the dedicated root.
Audit persistence rejects symlink and non-regular `audit.json` destinations
without dereferencing, replacing, or otherwise modifying them or their targets.
For a missing or ordinary audit file, deterministic JSON is written to an
isolated ordinary temporary file under the owner root and atomically replaced
only after the destination is checked again.
No package installation, global PATH/config edit, cleanup, reset, or repair is
attempted. An existing checkout is fetched only when it is demonstrably an
interrupted clone: `.git` is a directory, the raw origin is the exact official
HTTPS URL, HEAD is absent, and no worktree content exists outside `.git`. If
refs are absent, the bounded fetch is limited to `v1.16.0` and
`FETCH_HEAD^{commit}` is peeled before comparison, so an annotated tag object
is not mistaken for its commit. A repeated attempt may instead reuse only the
sole exact local `refs/tags/v1.16.0`; that ref is peeled and must resolve to the
frozen commit. Extra, malformed, or wrong refs block without fetch or repair.
After either recovery path, detached checkout targets the fixed commit, HEAD is
verified again, and cleanliness is checked before any submodule action.
Failure or timeout is audited without deleting partial objects. A valid
mismatched HEAD or any foreign content blocks without fetch.

Root, ancestor, `audit.json`, unknown top-level, and outbound symlinks remain
blocked. Git-tracked symlinks below the source directory are allowed only when
their targets resolve strictly inside that source directory; loops, missing
targets, and special files are rejected. The coordinator must review and rerun
the offline checks before any separately bounded owner-side attempt.

Even after a successful firmware build, `native_sih_runtime`,
`native_dds_transport`, and `flight_response` remain `NOT_RUN` and the final
method remains `NOT_COMPLETE`. The PX4/SIH runtime, XRCE Agent, DDS transport,
real sea trial, terminal result, and the 28.2g research plant remain separate,
unqualified gates. Policy inference, RL attempts, physics samples, and training
budgets stay zero.
