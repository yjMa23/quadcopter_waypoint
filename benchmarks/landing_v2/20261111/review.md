# Independent whole-branch review

Reviewed ab8505b..8e3840f, read-only, by one fresh-context reviewer. No physics, training, collection or edits by reviewer. Assessment: with fixes; Critical0, Important2.

1. Important: the fourth solved substep could transfer authority after the cached one-hot was encoded. Fixed by synchronizing immediately after Supervisor.step. Actual approach_static16 regression failed before fix and passed after fix, with5 final-substep handovers and correct BC flight mask. Historical teacher data remains caveated; no recollection.
2. Important: float32 absolute stamps quantized a20ms delayed observation differently at different uptime, and changed saved BC actions by up to0.00251216 on1024 saved flight observations. Fixed float64 stamps/subtraction; test catches old age difference4.15e-5 and now gives exact encoded observations/actions at offsets0/1000/2000. This proves input/action drift, not success-rate causation.
3. Reviewer Minor regraded Important: seeded partial reset cleared every row's future scene cursor. Fixed selected IDs only; actual16-env RED showed14 unselected differences; release1/16 reset tests pass.

Minor test weakness was regraded as required T3 verification and addressed: an actual SDK Env sensor-boundary probe changes cached contact truth and unexecuted future motion parameters, while using actual native body/deck reads. Truth-only evaluation changes, but SensorPacket/encoder/actions/estimated authority remain exact. Native state and truth cache are restored, zero physics steps are performed, and no policy success is manufactured. Existing pure unrelated-dictionary test is no longer used as the information-flow evidence. See state_boundary.json. No deferred review findings remain.

One fix pass, no second reviewer or expanded learning budget. No learned-policy, real-PX4, visual or GPU-physics success inferred from review.
