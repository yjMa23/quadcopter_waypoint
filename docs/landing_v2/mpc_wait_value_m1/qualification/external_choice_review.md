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
