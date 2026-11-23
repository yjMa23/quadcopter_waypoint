# PX4 SIH bounded noninteractive smoke V1

This is a software-only owner runner for one already-built PX4 v1.16.0 SIH
smoke. It does not authorize a Codex worker to launch PX4. Source is pinned to
commit `6ea3539157ca358c70a515878b77077af7d4611d`; the native ELF SHA-256 is
`0e98b66c5727f0a75fbf61ca8bcb9db0e60705660950c0b716cb888d7c734ca5`.
The airframe setting is the official SIH quad-X mapping
`PX4_SYS_AUTOSTART=10040`.

## Why the launch is noninteractive

At that pinned commit, `platforms/posix/src/px4/common/main.cpp` parses `-d` by
setting `pxh_off=true`. Startup then selects `wait_to_exit()` instead of
`Pxh::run_pxh()`. The owner runner therefore invokes the ELF directly with
`-d`, a validated rootfs, and instance zero. It never invokes `make`. The PX4
Debug launch source supplies the `10040` mapping for `sihsim_quadx`.

The default command is read-only:

```sh
python3 scripts/landing/px4_sih_bounded_smoke_v1.py --preflight
```

If the dedicated target is absent, the owner may explicitly provision it:

```sh
python3 scripts/landing/px4_sih_bounded_smoke_v1.py --prepare-target
```

Preparation accepts only the fixed `bounded_smoke_v1` leaf beneath the pinned,
already-existing owner root. It creates only that leaf with exact `0o700`
permissions: no recursive parent creation, cleanup, replacement, or deletion.
All existing boundaries must be non-symlinked, and the target must be empty and
have the owner root's uid/gid. Safe empty re-entry reports `ALREADY_PREPARED`.
Nonempty, symlinked, wrong-permission, wrong-owner, foreign, unreadable, and
creation-raced states are blocked unchanged. Its canonical report remains
`NOT_QUALIFIED` with `FINAL_METHOD=NOT_COMPLETE`.

Only the owner, after independent review, may request the single attempt:

```sh
python3 scripts/landing/px4_sih_bounded_smoke_v1.py --execute
```

Preflight verifies non-symlink boundaries, the exact source HEAD and binary
hash, regular executable ELF identity, rootfs startup file, saved Ninja
generator, an existing empty isolated target, process/instance isolation, and
required UDP endpoint availability. Missing, unreadable, or ambiguous state
blocks execution. It does not create or repair directories.
Neither preflight (default or explicit) nor execute provisions the target.

## Runtime bounds and report

The launch has no PTY and no stdin. Both stdout and stderr are nonblocking
pipes supervised with selectors. They share a hard 262144-byte retained-output
budget and a 30-second wall-clock limit. Prompt flood, byte overflow, timeout,
or supervision failure triggers process-group `SIGTERM`, a bounded grace, then
`SIGKILL`; descendant session membership is checked afterward. Nothing is
written to inherited terminal output, and the old 2.2 GiB log is neither read,
deleted, nor cleaned.

Canonical JSON records the exact argv/cwd/environment overlay, observed
identities, failed gates, per-stream and total observed/retained bytes,
truncation, stop reason, exit status or signal, termination trace, descendant
cleanup, and verdict. Preflight and runtime are always `NOT_QUALIFIED`. The
same fail-closed contract covers spawn and supervision exceptions. A `Popen`
failure is reported as structured `BLOCKED`/`NOT_QUALIFIED` state with
`process_started=false`; it has no process session to signal and never causes
an unrelated process-group kill. After a successful spawn, exceptions from
pipe setup, selector registration or selection, reads, unregister/close, or
wait trigger bounded session `SIGTERM`/`SIGKILL` cleanup. The report preserves
the original exception type and message, `supervision_error` stop reason,
return code, cleanup errors, and remaining-session evidence. Cleanup failures
cannot replace the original exception or escape as a traceback. Any exception
or incomplete cleanup remains `NOT_QUALIFIED` and can never prove SIH.

The report records console clues for the `simulator_sih` module, simulator
connection, and nonzero time/step/update values, but stdout and stderr are
controlled by the launched process and cannot authenticate PX4 internal state.
Even a clean zero exit printing every expected marker therefore cannot pass.
Qualification needs separately reviewed, independently observed internal state
and dynamics progression that this V1 console runner does not provide.
Contradictory/fabricated-looking text, a pxh prompt, flood, timeout, early exit,
or incomplete cleanup also fails closed.

On failure, retain the JSON for review, confirm no session members remain, and
fix the owner-side prerequisite before a separately reviewed future attempt.
Do not retry by using `make`, remove old logs, or clean worktrees.

This smoke does **not** qualify DDS/XRCE traffic, flight response, the 28.2 g
research airframe, research physics, policy inference, real flight, deck
contact, or physical safety. SIH is not the 28.2 g research aircraft and is not
evidence of deck contact. `FINAL_METHOD` remains `NOT_COMPLETE`.
