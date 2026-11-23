# PX4 XRCE Agent source gate v1

This phase-020 gate is a read-only, standard-library static inspection of a supplied CMake source tree. It performs no network activity, native build, package installation, Agent or PX4/SIH execution, ROS 2/DDS transport, physics, policy, RL, training, or hardware work.

The configured expected upstream is `https://github.com/eProsima/Micro-XRCE-DDS-Agent.git`, tag `v2.4.3`, commit `73622810d984349b80bbac0ef55fc0b694d62222`. These are expected constants, not an observed or verified Git identity. Even a clean result establishes only a source/CMake structural `PASS`; it makes no native-build, Agent-execution, DDS, flight, dynamics, or research-qualification claim.

`inspect_source(Path(...))` returns a dictionary. Missing source, a tree without a recognizable CMake source graph, or unsafe or ambiguous content returns `status=BLOCKED`. Every result permanently reports `qualification=NOT_QUALIFIED` and `final_method=NOT_COMPLETE`. The report also explicitly marks source identity as unverified.

The traversal rejects symlink and non-regular graph entries, read/stat/traversal and UTF-8 failures, more than 2,048 files, any file over 1,000,000 bytes, or more than 8,000,000 aggregate bytes. It audits `CMakeLists.txt` and `.cmake` files. Findings include `DOWNLOAD`, `EXECUTE_PROCESS`, `FETCHCONTENT_POPULATE`, `EXTERNALPROJECT`, `DYNAMIC`, `UNPINNED`, `UNDECLARED`, and `AMBIGUOUS`. The policy fails closed for malformed syntax, dynamic command or dependency names, moving Git references, and undeclared availability requests. A `FetchContent_Declare` URL is accepted only when `URL` has a static literal value accompanied by an exact `URL_HASH SHA256=<64 hex characters>` pin. Missing URL values, missing, weak, short, or dynamic hashes, `URL_MD5`/MD5, and dynamic URLs are blocked. Git declarations require a literal 40-hex-character `GIT_TAG` commit.

This is a conservative static text audit, not an executable-build sandbox. It does not run CMake, fetch source, or verify that a digest identifies actual downloaded content or that a Git commit represents the expected upstream source identity. A `PASS` therefore provides no build-safety or verified-source-identity guarantee.

Campaign provenance remains unchanged: the user goal is the 28.2g research aircraft, not x500. 39D, u020/actor RMS, DecisionB, and prior failures remain unchanged. R2 is `BLOCKED_DATA`; R8 is `BLOCKED_REQUIREMENTS`. The accepted PX4 SIH ULog structural PASS supplies neither XRCE source nor DDS evidence.
