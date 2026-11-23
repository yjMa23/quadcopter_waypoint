# Pinned Fast-CDR 2 native dependency staging

This owner-side helper stages only official Fast-CDR tag `v2.2.0` from
`https://github.com/eProsima/Fast-CDR.git`, peeled to commit
`8ceade3fa45c2bf4bd536a8dab5f1e27aeab7c69`. Review the script and this
identity independently before execution.

Running the script with no mode, or with `--preflight`, is read-only. It checks
the fixed path ancestry, ownership and preserved state, Git and CMake tools,
Bubblewrap availability, and at least 5 GiB free space. Before any Git command,
it walks the entire source and `.git` administration trees without following
links. Source symlinks, nested `.git` entries, special files, hard links,
partial administration, packed or loose `refs/replace`, object alternates,
unexpected hooks, and unexpected local configuration are rejected. It neither
creates the staging root nor accesses the network:

```text
/usr/bin/python3 -B scripts/landing/px4_xrce_fastcdr2_native_v1.py --preflight
```

Only the owner may opt into mutations with `--execute`. Source, build, install,
and the atomic report remain below
`.dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1/fastcdr2/`. Unknown,
foreign, symlinked, dirty, or ambiguous preserved state is rejected and is
never reset, cleaned, deleted, or overwritten. Partial state is retained for
inspection and a later safe resume.

Git is invoked using argv only with system/global configuration, prompting,
credentials, rewrites, inherited Git variables, executable hooks, replacement
refs, external object stores, and non-HTTPS protocols disabled. Fetch is
limited to 300 seconds. Every Git read uses both `--no-optional-locks` and
`GIT_OPTIONAL_LOCKS=0`; preflight therefore does not create, lock, refresh, or
otherwise update the index. Offline regression coverage compares the real
index bytes and key stat metadata before and after preflight. Every child is
placed in a new process group; the whole group is terminated on timeout,
launch/supervision error, interruption, or a 256 KiB combined-output overflow.

CMake configures source and build directories directly: there is no unpinned
CMake external project, automatic third-party update, or submodule update.
FetchContent flags and disabled registries are passive defenses and do not, by
themselves, prove that no download can occur. The active network boundary is
Bubblewrap with a new network namespace: an owner-only bounded capability probe
must first succeed with `--unshare-net`, a read-only host root, `/proc`, `/dev`,
a temporary `/tmp`, and `--die-with-parent`. Failure is closed, with no host
CMake fallback. Configure, build, and install each run inside that same
network-denied namespace. The vetted source is bound read-only and only the
dedicated owner-owned build and install directories are writable binds. The
install prefix remains the isolated `install/` directory, jobs are capped at
two, and each CMake stage is limited to 900 seconds. The helper never uses
sudo, installs system packages, pushes a branch, or merges one.

`identity_verified` records the exact URL/tag/peeled commit check;
`source_verified` additionally requires the detached HEAD and clean checkout;
`build_verified` requires configure, build, install, and expected isolated
artifacts. Failures keep unearned fields false and omit claims of observed
provenance. Even a PASS builds only Fast-CDR 2: it does not build or qualify the
XRCE Agent or any DDS transport, and it does not change `R2=BLOCKED_DATA`,
`R8=BLOCKED_REQUIREMENTS`, the unqualified R3, or `FINAL_METHOD=NOT_COMPLETE`.
