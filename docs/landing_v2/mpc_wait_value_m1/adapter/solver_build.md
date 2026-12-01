# 089 numerical solver qualification

The ROS-free C++ probe invokes the generated acados nonlinear OCP and independently evaluates its candidate. The checked-in JSON records the frozen model, matched model, actual linked libraries and a relocated binary replay. No Isaac episodes ran during these checks.

## Reproduce on Ubuntu 22.04 x86_64

Use CPython 3.10, the venv module, g++ 11, GNU Make, CMake, Eigen3 and nlohmann JSON. Run from the recovery checkout. Select three output directories outside the source tree.

```bash
set -euo pipefail
src="$PWD/third_party/mpc_wait_value_m1/adapted"
tools_dir="/path/to/isolated/toolchain"
bash "$src/install_toolchain.sh" "$tools_dir"
export ACADOS_SOURCE_DIR="$tools_dir/deps/acados"
export MPC_PYTHON="$tools_dir/venv/bin/python"
MPC_BUILD_DIR="/path/to/frozen-build" bash "$src/qualify_frozen.sh"
MPC_BUILD_DIR="/path/to/matched-build" bash "$src/build_pinned.sh"
```

The install entry fetches pinned upstream sources and wheels. Both subsequent build entries operate offline. Each writes a generation manifest, library identity from the dynamic linker and the numerical solve to its own build directory. The matched entry additionally runs an off-axis rate perturbation through the same nonlinear solver. The output includes `cmake/isaac_observed_nmpc` for numerical observation queries.

## Interpretation

The frozen probe uses the upstream four-support, 1.5 kg model. The 089 probe uses the archived simulated mass and inertia, measures body angular velocity separately from its commanded rate, and propagates the limited body moment at 10 ms. It holds its command over a 50 ms optimization node. FRD contact kinematics use one physical quantity for each proxy margin. Historical support rows retained in the acados inequality layout have an inactive constant margin of 1.

The 35 mm proxy evaluates the requested touchdown metric. The native USD collider bottom is approximately 15 mm below the root. The generated OCP and toolchain can be qualified numerically before resolving this geometric difference. Neither probe supplies Otter forecast calibration or contact observations. The generated candidates do not admit a COMMIT/WAIT comparison.

The original j-host runtime package subsequently reached wlsea1 with SHA-256 `692468651288a78f93cf9a6ac13d157fd01412a306772eec88ecd5e9122d4a47`. Both packaged CLI contract tests passed on wlsea1. The transfer and the target-side checks are recorded in `engineering_evidence/original_j_transfer_verified.json`.
