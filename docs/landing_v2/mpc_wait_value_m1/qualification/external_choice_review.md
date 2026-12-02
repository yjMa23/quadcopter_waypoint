# External choice review

The archived 089 diagnostic produced 171 numerical successes from 199 solves and
28 failures. Legality was null for every result. Thirty-three numerical successes
occurred after the necessary 8 s cutoff for the fixed 1 s horizon plus 1 s dwell.
Consequently these records are not legal COMMIT or WAIT candidates.

The external seam freezes the actual `ContactWindowTask` bound witness before its
automatic handover. Observation is read-only and a matching same-tick receipt is
single-use. COMMIT still uses the original owner and command qualification path
and requires at least the fixed common 1 s dwell. Invalid receipt operations do
not consume a valid receipt.

Live 089 WAIT legality remains **UNOBSERVABLE**, with no physical admission. The
current prediction guard has no qualified runtime envelope or owner adapter, so
WAIT fails closed as unknown; no caller boolean, arbitrary margin, STATIC proof,
or terminal-only solve is accepted. The standalone fixture tests software
semantics only and does not validate a positive WAIT witness.

The exact next dependency is a native adapter that binds the current immutable
packet, prior approach command, owner identity/generation and deadline to five
complete consecutive 10 ms cells, each accepted by the existing validator/guard.
Any known unsafe cell must yield negative; missing source qualification or any
incomplete cell must remain unknown.

## Verification evidence

The regression now constructs the frozen static synthetic request, passes it
through the actual `ContactWindowTask` guard, binder and solver, and requires a
bound witness before testing the receipt. It checks the original ascending
opportunity order (`1000.5`, then `1001.0`), legacy automatic handover, external
no-auto-commit, repeated observation, unknown WAIT, a non-consuming stale
receipt, same-tick COMMIT, and duplicate consumption. The `negative_wait` check
is deliberately an unqualified WAIT rejection: no native negative five-cell
proof is available, so it must not be described as validated native legality.

The exact intended pinned build/run command is:

```sh
cmake -S third_party/mpc_wait_value_m1/adapted -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DACADOS_PREFIX="$ACADOS_PREFIX" -DTERMINAL_LANDING_DIR="$TERMINAL_LANDING_DIR"
cmake --build "$BUILD_DIR" --target external_choice_regression -j4
"$BUILD_DIR/external_choice_regression"
```

This worker environment exposed neither an acados header prefix nor the
generated backend source directory, so that linked command could not be run and
no compiled PASS is claimed here. Both changed translation units did pass these
actual local syntax checks:

```sh
g++ -std=c++17 -fsyntax-only -Ithird_party/mpc_wait_value_m1/adapted/src/aruco_precision_landing_cpp/include -I/usr/include/eigen3 third_party/mpc_wait_value_m1/adapted/src/aruco_precision_landing_cpp/src/contact_window_task.cpp
g++ -std=c++17 -fsyntax-only -Ithird_party/mpc_wait_value_m1/adapted/src/aruco_precision_landing_cpp/include -I/usr/include/eigen3 third_party/mpc_wait_value_m1/adapted/src/aruco_precision_landing_cpp/test/contact_window_interface_offline/external_choice_regression.cpp
```

Both returned exit status 0. All ten frozen Python checkers also returned exit
status 0; the external checker reported
`PASS_EXTERNAL_CHOICE_STATIC_INTERFACE_ONLY`, explicitly leaving the linked
regression for independent pinned-toolchain execution.
