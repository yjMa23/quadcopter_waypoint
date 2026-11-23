# Pinned PX4 v1.16.0 native build

This runner is an owner-side firmware build prerequisite, not a worker-side
experiment. The candidate worker may inspect `--plan` and run offline tests,
but must not use `--execute`, access the network, clone dependencies, build,
launch SIH, publish ROS/DDS data, or arm hardware. Only the owner may choose to
execute the fixed ignored leaf.

The source is frozen to the official
`https://github.com/PX4/PX4-Autopilot.git` tag `v1.16.0`, peeled commit
`6ea3539157ca358c70a515878b77077af7d4611d`. HEAD is checked before recursive
submodule acquisition. Submodules must exactly match the superproject's pinned
gitlinks. The only build is `make px4_sitl_default`; it does not start a
simulator. The later official SIH procedure is documented at
https://docs.px4.io/v1.16/en/sim_sih/index but is deliberately not run here.

The runner fails closed. Missing tools, disk or memory, clone/network/SSL
errors, timeouts and a mismatched HEAD are `BLOCKED`. Misaligned gitlinks,
build failure, and a missing or non-executable artifact are `FAIL`. Only a real
executable `build/px4_sitl_default/bin/px4` after all preceding checks qualifies
`native_px4_binary=PASS`. Audit JSON records prerequisites, HEAD, recursive
submodule status, and full bounded command results under the dedicated root.
No package installation, global PATH edit, cleanup, reset, fetch of an existing
checkout, or repair is attempted.

Even after a successful firmware build, `native_sih_runtime`,
`native_dds_transport`, and `flight_response` remain `NOT_RUN` and the final
method remains `NOT_COMPLETE`. The PX4/SIH runtime, XRCE Agent, DDS transport,
real sea trial, terminal result, and the 28.2g research plant remain separate,
unqualified gates. Policy inference, RL attempts, physics samples, and training
budgets stay zero.
