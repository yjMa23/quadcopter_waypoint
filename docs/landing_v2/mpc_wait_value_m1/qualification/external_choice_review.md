# External choice review

The archived 089 diagnostic produced 171 numerical successes from 199 solves and
28 failures. Legality was null for every result. Thirty-three numerical successes
occurred after the necessary 8 s cutoff for the fixed 1 s horizon plus 1 s dwell.
Consequently these records are not legal COMMIT or WAIT candidates.

The external seam freezes the actual `ContactWindowTask` bound witness while the
task remains `WAIT` and the owner remains `TERMINAL_READY`. It does not set the
locked time, request handover, or emit a terminal command. Observation is
read-only and an exact same-tick receipt is single-use. Only COMMIT sets the
locked time and enters the original handover path. The receipt binds prediction
generation, source sequence and point index in addition to task, owner, binder,
clock and fixed-deadline identity. Invalid receipt operations do not consume a
valid receipt.

COMMIT no longer imposes an artificial one-second minimum horizon before the
endpoint. It retains the original finite opportunity ranking and requires the
fixed absolute mission deadline to leave the common one-second dwell after the
selected endpoint.

Live 089 positive WAIT legality remains **UNOBSERVABLE**, with no physical
admission. Deadline arithmetic can provide genuine negative evidence, and the
adapter accepts only concrete `ContactApproachCoverage` and
`ContactDelayPrefixResult` products for model evidence. It accepts no caller
boolean, arbitrary margin, solver-success flag, mock result, STATIC proof, or
terminal-only solve. A continuous 5 ms numerical prefix is explicitly software
synthetic and is not five native 10 ms safety cells. No synthetic result is
promoted to native qualification.

The exact next dependency is a native adapter that binds the current immutable
packet, prior approach command, owner identity/generation and deadline to five
complete consecutive 10 ms cells, each accepted by the existing validator/guard.
Any known unsafe cell must yield negative; missing source qualification or any
incomplete cell must remain unknown.

## Verification evidence

The regression uses the actual reference scenario epoch (`20260923`), constructs
the frozen static synthetic request, passes it
through the actual `ContactWindowTask` guard, binder and solver, and requires a
bound witness before testing the receipt. It checks the original ascending
opportunity order beginning at `1000.5` (the solver stops on the first bound),
legacy automatic handover, external `WAIT`/`TERMINAL_READY` no-auto-commit,
repeated observation, unknown WAIT, a non-consuming stale receipt, same-tick
COMMIT, and duplicate consumption. The independent `negative_wait` case verifies
that an endpoint lacking dwell invalidates COMMIT without falsely proving WAIT
unsafe, and that the UNKNOWN rejection does not consume the receipt.

The exact intended pinned build/run command is:

```sh
cmake -S third_party/mpc_wait_value_m1/adapted -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DACADOS_PREFIX="$ACADOS_PREFIX" -DTERMINAL_LANDING_DIR="$TERMINAL_LANDING_DIR"
cmake --build "$BUILD_DIR" --target external_choice_regression -j4
"$BUILD_DIR/external_choice_regression"
```

The pinned GCC 11.4/acados/generated-089 build and linked binary passed. The
fixture now represents the exact deterministic static source with zero source,
initial-state, and control error radii, and evaluates every 5 ms prediction point
from the same synthetic trajectory generator. This removed the prior internally
inconsistent held-node interpolation and recursively expanding nonzero execution
ball; it did not widen a physical or safety threshold. The linked result was:

```text
PASS external_choice_regression; positive WAIT gate not validated
```

The bound-witness assertion remains strict; no mock FSM, fake witness, or
weakened transition test replaced it. Native positive WAIT remains outside this
PASS because the separately qualified five-native-cell owner is still missing.
The completed 64210 approach acquisition is now passed through the typed WAIT adapter. Its arrived
packets and applied controls remain causal, but the archive contains no certified continuous native
motion, actuation/execution, or collision/support bounds. The adapter therefore reports `UNKNOWN`
with that exact missing input; it does not relabel archived numerical records or physics truth.

The consumer binds all five 10 ms cells to the prepared epoch/tick/source/controller/owner receipt.
Missing, negative, stale, changed, or synthetic evidence is non-consuming. A genuine native receipt
is consumed once, retains approach ownership, emits no command, and gates replanning until exactly
five subsequent owner-rollout observations. Deadline qualification uses the earliest feasible
terminal/support time after the 50 ms WAIT plus the unchanged 1 s dwell; the old endpoint alone can
only invalidate COMMIT.

The changed translation units also passed these actual local syntax checks:

```sh
g++ -std=c++17 -fsyntax-only -Ithird_party/mpc_wait_value_m1/adapted/src/aruco_precision_landing_cpp/include -I/usr/include/eigen3 third_party/mpc_wait_value_m1/adapted/src/aruco_precision_landing_cpp/src/contact_window_task.cpp
g++ -std=c++17 -fsyntax-only -Ithird_party/mpc_wait_value_m1/adapted/src/aruco_precision_landing_cpp/include -I/usr/include/eigen3 third_party/mpc_wait_value_m1/adapted/src/aruco_precision_landing_cpp/src/wait_qualification_adapter.cpp
g++ -std=c++17 -fsyntax-only -Ithird_party/mpc_wait_value_m1/adapted/src/aruco_precision_landing_cpp/include -I/usr/include/eigen3 third_party/mpc_wait_value_m1/adapted/src/aruco_precision_landing_cpp/test/contact_window_interface_offline/external_choice_regression.cpp
```

All returned exit status 0. All ten frozen Python checkers also returned exit
status 0; the external checker reported
`PASS_EXTERNAL_CHOICE_STATIC_INTERFACE_ONLY`, explicitly leaving the linked
regression for independent pinned-toolchain execution.
