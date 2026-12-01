#!/usr/bin/env bash
# Independently rebuild and solve the frozen upstream 1.5 kg OCP without an Isaac process.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
upstream="$root/../upstream"
a=$(realpath "${ACADOS_SOURCE_DIR:?set the pinned acados checkout}")
py=$(realpath -s "${MPC_PYTHON:?set the isolated venv python path}")
out=$(realpath -m "${MPC_BUILD_DIR:?set an output directory}")
export ACADOS_SOURCE_DIR="$a" LD_LIBRARY_PATH="$a/lib" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$out/mpl"
unset PYTHONHOME PYTHONPATH
source "$root/scripts/verify_toolchain.sh"
pkg="$upstream/src/aruco_precision_landing_cpp"
mkdir -p "$out/objects"
"$py" "$upstream/scripts/generate_terminal_landing_ocp.py" \
  --config "$pkg/config/terminal_nmpc_synthetic_development.json" --acados-source "$a" \
  --output "$out/generated" --regularize-method PROJECT
flags=(-std=c++17 -O2 -DTERMINAL_CURVATURE_GUARD=1 -I"$pkg/include" -I"$out/generated"
  -I"$a/include" -I"$a/include/blasfeo/include" -I"$a/include/hpipm/include" -I/usr/include/eigen3)
objects=()
for src in terminal_nominal_model terminal_nmpc_solver terminal_synthetic_deck_trajectory contact_relative_state deck_plane_geometry; do
  obj="$out/objects/$src.o"
  g++ "${flags[@]}" -c "$pkg/src/$src.cpp" -o "$obj"
  objects+=("$obj")
done
g++ "${flags[@]}" "$root/solver_probe.cpp" "${objects[@]}" -L"$out/generated" -L"$a/lib" \
  -Wl,--disable-new-dtags,-rpath,"$out/generated:$a/lib" -lacados_ocp_solver_terminal_landing -lacados -lhpipm -lblasfeo -lm -o "$out/solver_probe"
"$out/solver_probe" >"$out/solve_static.json"
ldd "$out/solver_probe" >"$out/ldd.txt"
