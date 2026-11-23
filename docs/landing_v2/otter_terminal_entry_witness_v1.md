# Otter terminal-entry witness v1

This witness is a deterministic, offline explanation of three deliberately selected archived Isaac-surrogate cases. It does not run inference, physics, training, ROS, acquisition, or native simulation, and it is not PX4 or real-sea qualification.

In `w64001-i62000-d090`, raw contact first appears at 6.81 s. Intermittent truth-safe samples prevent the required continuous 120 ms truth dwell until 8.63 s. The supervisor locks at 8.68 s, applied unload begins at 8.69 s and completes at 9.09 s, and the first retained interval ends at 9.10 s. At the 10.00 s deadline the inclusive retained duration is therefore 0.91 s, leaving 0.09 s of the frozen 1.00 s requirement. Its frozen initial hold margin is -0.09 s.

The only completed controls compared here are `w64000-i62000-d090` and `w64001-i62000-d045`. Their hold starts are 7.66 s and 7.85 s, giving frozen initial margins of 1.35 s and 1.16 s respectively; both reach a 1.00 s hold. These selected controls diagnose entry timing, not a new independent performance sample or success rate.

The summary preserves each compressed trace hash, original global sample IDs, and interval endpoints. Episode time is `(flattened_index + 1) * 0.01 s`; global IDs are never treated as episode time. The pre-support window is half-open, while every emitted run has closed sample endpoints and inclusive 10 ms counting.

Truth-safe dwell resets and estimated-qualified dwell resets are reported separately. Their observable flags and source sample IDs do not justify assigning an unmeasured dynamic cause, so that cause remains `unknown`. Likewise, `recoveries=0` does not mean there were no earlier raw contact losses: supervisor recovery requires 40 ms of continuous qualified support, then a later debounced 60 ms qualified loss while authority is still flying.

This explanation is separate from the already-known 36-slot aggregate counts and from the previous seed-62003 descent-stage analysis. It retains Decision B and all prior negative results. The next experimental implication is to test terminal-entry deadline headroom explicitly in a future authorized experiment; this witness neither launches such an experiment nor selects a new policy setting.

The committed `summary.json` is generated from the hash-pinned traces by `build_witness(Path)` and the script CLI. It makes no physical-causation claim beyond recorded fields.
