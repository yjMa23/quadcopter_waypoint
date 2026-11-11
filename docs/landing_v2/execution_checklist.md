# T0–T9 execution checklist

| Task | Result / verification |
| --- | --- |
| T0 | Committed target/archive; original target byte-identical; local archive tag points to ab8505b |
| T1 | Pure PX4 contract PASS; actual firmware/messages/agent unavailable, SITL NOT_RUN |
| T2 | Rigid-point math, transport derivative, 39D schema/hash tests PASS |
| T3 | Causal estimate/queue/validity and truth separation tests PASS; actual vision not integrated |
| T4 | Derivative/envelope tests PASS; native CPU1/16 reset/readback PASS; legacy stress distribution correction tested |
| T5 | Route A acceleration/attitude feasibility tests PASS; surrogate only, Route B absent |
| T6 | Direct SDK bases, physical sample timing, intrinsic and external-cut real-wrapper checks PASS |
| T7 | Rules and frozen reward; moving19/32, rotating20/32, combined22/32 preliminary validation; failures retained |
| T8 | Teacher budget FAIL (minimum257 physical attempts,256 retained); collector corrected without recollection; BC30 completed; four bounded PPO runs in progress |
| T9 | Pending final formal evaluation, videos, legacy compatibility, full suite, independent review and commits |

This checklist records execution of the existing plan; it does not replace the design or authorize further experiments.
