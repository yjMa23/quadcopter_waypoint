# Stock SIH authority trial v1 software contract

This candidate is an inert R3/R7 software contract for a possible future owner-only
stock PX4 SIH authority/response trial. It does not grant experimental authorization.
Import, default invocation, `--checker`, and even the presently blocked `--execute`
path create no process, namespace, network, DDS endpoint, physics, policy, training,
evaluation, simulated mode/arm request, or transmission. There is no hardware path.
The frozen plan is raw SHA256
`7f84364db4598ced961b3002e613873cb696ddc983ac7f266781c03ae968270c`;
the offline checker is
`b44f5f486dc5529a9e38f2ce14ce9b5c7f6f6ccef12be2ba713ef81626e10963`.

## Fail-closed owner boundary

The native owner adapter is deliberately unimplemented. A later change and independent
source audit must implement and verify all of the following before execution can exist:

- a separately owner-created, prospective, one-shot registration with an exclusive,
  previously unconsumed receipt; the runner may neither register itself nor reuse trial
  138, retry a failed receipt, offer force/bypass, or relax normal health/failsafe checks;
- exact hashes for this candidate, the stock trial-138 ELF
  `a35f9a5ffe6cd5fd9ab392bedcf5838c0b75b6b5fdb817e3cb178cc30460e349`,
  Agent, rootfs, message types, plan, diagnostic source, and all other executable inputs;
- an independently resolved relationship between required base tree
  `485fdb3efc951464ad05ef07b512d37bc9a3456e` and candidate base
  `a1ebfd5ab3bd84e208f2201b7546d6fd883c9fc6`; mismatch blocks execution;
- a live exclusive owner lease, matching mission/base epoch, no active phase or jobs,
  and an absolute monotonic deadline;
- private PID and network namespaces, exactly loopback-only networking with no default
  route, private `/dev` and `/tmp`, read-only host root, and only the exact fresh output
  directory writable. Serial, USB, physical platforms, host DDS, and external networks
  are forbidden;
- verified native executable and process identities and the expected DDS endpoint graph,
  checked before authority and continuously thereafter. Any mismatch enters stop/failure.

The registration must freeze the prospective reference, diagnostic perturbation, source,
epoch/timing joins, thresholds, response envelope, and every hard count. Nothing may be
inferred from trial 138 logs or selected from runtime defaults. Offline checking cannot
qualify native response.

## Evidence and state semantics

The future state order is `pre-authority` → normal native mode request/ack → normal native
arm request/ack → observed native offboard/armed → controller consumption → actuator
response → measured stock-SIH response → independent stop, with any error transitioning
to retained `failure`. Ack, health, publication, a nonzero setpoint, or controller output
does not substitute for later evidence. Epoch-matched causal timestamps must distinguish
the registered reference, native controller consumption, actuator response, and measured
state response. `evidence_complete()` requires all fourteen frozen observations to be the
literal boolean `True`; it is diagnostic and never authorizes an operation.

## Budget, termination, and retention

`TrialBudget` provides pure in-memory spend-before-effect accounting. Every future PX4,
Agent, and observer launch (exactly one each), publish, query, and other side effect must
reserve its count first. Limits must include the stock native cap of 8192 physics steps,
finite transmission/query totals, one cumulative wall-clock deadline, bounded subprocess
waits, and bounded combined output. A rejected reservation changes no counter. Exhaustion
immediately enters an independent stop path.

That stop path must attempt native disarm/stop independently of the experiment path, send
bounded TERM/KILL only to owned processes, wait/reap with fixed deadlines, and prove that
none remain. The exclusive receipt becomes permanently consumed when an attempt starts,
including pre-authority failure. Complete reports, logs, counters, terminal state, cleanup
results, and every primary and cleanup failure must be atomically retained in the exact
output directory; failure cannot be relabeled or automatically retried.

Trial 139's numerical patch, trial 137's disarmed-only gate, and the frozen research
baseline remain unchanged. Stock trial 138 is only a future registered engineering proxy,
not the matched deck-capable research vehicle. This contract adds no external plant,
physics, DDS, native process, policy, training, evaluation, physical qualification, or
actual simulated authority. `FINAL_METHOD=NOT_COMPLETE`. After candidate acceptance, an
independent owner source audit, preflight, and separate registration are still mandatory.
