# Scoped pre-evaluation review

Independent read-only review through `superpowers:requesting-code-review`, diff from 84b0a3a. No Kit or physical attempts.

Important finding fixed before freeze: a queued pre-reset sensor packet can share the reset initialization timestamp. Timestamp ordering alone could invalidate new load evidence. Owned sampled-row masks now fence reset rows in pending packets. Older and equal timestamps have RED/GREEN regressions.

Final reviewer found no remaining important correctness defects in causal inputs, exact actor/RMS compatibility, budget admission, loading bounds or authority paths. Reviewer independently ran the new tests: 22 passed. Its remaining narrow gap, abort episode serialization, was then added to the real-method no-Kit test and passed (1 selected). The harness executes actual `_apply_action`/`_get_dones`; only native asset boundaries are replaced.

The sole whole landing_v2 run had 85 passed, 3 failed because archived BC diagnostic assets have the old control contract. The three historical stock-only synthetic tests now explicitly declare their original metadata contract in a local fixture; production strict validation was not relaxed. Targeted rerun: 3 passed. No second whole-suite run. Raw XML/stdout remain under ignored outputs; compact counts in validation.json.
