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

Only the owner, after independent review, may request the single attempt:

```sh
python3 scripts/landing/px4_sih_bounded_smoke_v1.py --execute
```

Preflight verifies non-symlink boundaries, the exact source HEAD and binary
hash, regular executable ELF identity, rootfs startup file, saved Ninja
generator, an existing empty isolated target, process/instance isolation, and
required UDP endpoint availability. Missing, unreadable, or ambiguous state
blocks execution. It does not create or repair directories.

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
cleanup, and verdict. Preflight is always `NOT_QUALIFIED`. Runtime PASS requires
three independent observations: the internal `simulator_sih` module, simulator
connection, and a nonzero internal time/step/update progression, followed by a
clean zero exit. Process creation, survival, timeout, zero exit, or printed
claims alone are never success. Contradictory/fabricated-looking text, a pxh
prompt, flood, timeout, early exit, or incomplete cleanup fails closed.

On failure, retain the JSON for review, confirm no session members remain, and
fix the owner-side prerequisite before a separately reviewed future attempt.
Do not retry by using `make`, remove old logs, or clean worktrees.

This smoke does **not** qualify DDS/XRCE traffic, flight response, the 28.2 g
research airframe, research physics, policy inference, real flight, deck
contact, or physical safety. SIH is not the 28.2 g research aircraft and is not
evidence of deck contact. `FINAL_METHOD` remains `NOT_COMPLETE`.
