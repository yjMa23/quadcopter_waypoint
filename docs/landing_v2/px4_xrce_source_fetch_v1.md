# Pinned XRCE Agent owner-side acquisition

This runner is a separately reviewable, owner-side staging tool. It pins the official
`https://github.com/eProsima/Micro-XRCE-DDS-Agent.git` tag `v2.4.3` to peeled commit
`73622810d984349b80bbac0ef55fc0b694d62222`. Its result remains `NOT_QUALIFIED` and
`NOT_COMPLETE`.

Run `python3 -B scripts/landing/px4_xrce_source_fetch_v1.py` for the default read-only
preflight. An owner may use `--execute` only after separate review and explicit approval
of the DevSpace build/package path. Execution is confined to
`.dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1`; it rejects symlink ancestors,
foreign staging content, a wrong remote, malformed Git output, and less than 5 GiB free.
Git configuration and prompts are isolated. The one fetch is bounded to 300 seconds and
combined output is bounded to 256 KiB, with process-group cleanup. Failures and partial
source are preserved for inspection, never reset, cleaned, or deleted.

Execution requires every staging directory to be owned by the invoking effective user.
Directory creation and report replacement use no-follow directory handles so an ancestor
rename cannot redirect writes. All inherited Git variables are removed, system/global
configuration is disabled, and existing local configuration is accepted only for inert
repository and exact origin metadata. The fetch uses the literal official HTTPS URL and
an HTTPS-only protocol policy; local rewrites, proxies, helpers, hooks, and filters fail
closed before network access. Every Git argv includes `-c core.hooksPath=/dev/null`.
Before Git can inspect a preserved repository, both its complete administration tree and
preserved working tree are checked without following links. The administration audit uses
a bounded native-layout whitelist. `packed-refs` is read only as a single-link regular file,
with explicit 256 KiB and 4096-line limits, strict syntax and object IDs, and only the pinned
`refs/tags/v2.4.3` plus normal `refs/heads/...` and `refs/remotes/...` namespaces. Standard
annotated-tag peeled lines are accepted only after that pinned tag. Packed or loose
replacement refs, malformed or oversized packed refs,
external alternates, object-injection artifacts, symlinks, special or hardlinked files,
unexpected descendants, executable hooks, and hooks other than non-executable `*.sample`
files are rejected. Local configuration keys and values must match the inert repository and
exact origin metadata. Blocked partial source is never deleted, reset, or cleaned and remains
available for inspection; only the fail-closed provenance report may be replaced.

Provenance always labels URL, tag, and SHA as expected. It records an observed commit
only after the official remote, peeled tag, and detached HEAD all match. A successful
HEAD match is followed by a fresh no-follow inspection of the actual checkout. Only the
source root's own `.git` administration directory is excluded: every nested `.git` path,
including a symlink, is rejected before it is followed or read. All other symlinks, special
entries, and hardlinked regular files also block provenance before `identity_verified` or
an observed commit can be recorded. A successful identity check is not qualification: R2 remains `BLOCKED_DATA`, R8 remains
`BLOCKED_REQUIREMENTS`, and R3 native Agent/DDS remains `NOT_RUN`.

This software job performs no real fetch, CMake, submodule operation, Agent build,
PX4/SIH, DDS, flight, or arming. The earlier XRCE CMake static gate is diagnosis only,
not execution safety or source-identity proof. Frozen research state is retained:
28.2g model, 39D, DecisionB, u020 SHA, and all negative results. Policy inference, RL
episodes, physics samples, and training remain zero. Real acquisition requires this
script to be reviewed separately and an explicitly approved DevSpace path.
