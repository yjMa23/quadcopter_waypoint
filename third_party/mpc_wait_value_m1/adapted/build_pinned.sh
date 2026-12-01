#!/usr/bin/env bash
# Build offline in a caller-owned directory, validating actual Git identities and the interpreter.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
a=$(realpath "${ACADOS_SOURCE_DIR:?set the pinned acados checkout}")
py=$(realpath -s "${MPC_PYTHON:?set the isolated venv python path}")
out=$(realpath -m "${MPC_BUILD_DIR:?set an output directory}")
export ACADOS_SOURCE_DIR="$a" LD_LIBRARY_PATH="$a/lib" PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME
source "$root/scripts/verify_toolchain.sh"
mkdir -p "$out/generated"
export MPLCONFIGDIR="$out/mpl"
cfg="$root/src/aruco_precision_landing_cpp/config/terminal_nmpc_089_single_proxy.json"
"$py" "$root/scripts/generate_terminal_landing_ocp.py" --config "$cfg" --acados-source "$a" \
  --output "$out/generated" --regularize-method PROJECT
cmake -S "$root" -B "$out/cmake" -DCMAKE_BUILD_TYPE=Release \
  -DACADOS_PREFIX="$a" -DTERMINAL_LANDING_DIR="$out/generated"
cmake --build "$out/cmake" -j4
"$out/cmake/solver_probe" >"$out/solve_static.json"
"$out/cmake/solver_probe" --measured-rate >"$out/solve_angular.json"
ldd "$out/cmake/solver_probe" >"$out/ldd.txt"
