"""Truth-only physical-time evaluation independent of estimated control handover."""

import torch


REWARD_EVENT_VERSION = "terminal-failure-abort-deadline-v1"
REWARD_EVENT_SEMANTICS = dict(
    version=REWARD_EVENT_VERSION,
    priority=("latched_fatal", "evaluator_failure", "control_abort", "success", "deadline"),
    settlement="policy-step-end-once-per-episode",
    external_cut="truncation-with-terminal-next-bootstrap",
)


class TerminalEvents:
    """Resolve per-row terminal outcomes and reward edges without reading simulator state."""

    REASONS = (
        "", "fatal", "premature_estimated_handover", "contact_lost_during_unload",
        "retention_failed", "control_abort", "success", "deadline",
    )

    def __init__(self, n, device):
        """Allocate outcome codes and episode event counts for n rows on device."""
        self.reason_code = torch.zeros(n, dtype=torch.long, device=device)
        self.success_event_count = torch.zeros_like(self.reason_code)
        self.failure_event_count = torch.zeros_like(self.reason_code)

    def reset(self, ids):
        """Clear outcome and reward latches for selected rows only; return nothing."""
        for value in vars(self).values():
            value[ids] = 0

    def resolve(self, success, failure, failure_code, control_abort, deadline, external_cut):
        """Return latched outcome masks and fresh reward edges from N-row evaluator/control flags.

        Call after the policy step's solved intervals so any failure suppresses raw success.
        Evaluator failure codes are latched physical reasons, never the latest truth flags.
        """
        pending = self.reason_code == 0
        code = torch.zeros_like(self.reason_code)
        # Assign low-to-high priority before committing once; overlapping causes pay once.
        code[deadline] = 7
        code[success] = 6
        code[control_abort] = 5
        code[failure] = failure_code[failure]
        code[failure_code == 1] = 1
        fresh = pending & (code != 0)
        self.reason_code[fresh] = code[fresh]
        terminated = self.reason_code != 0
        accepted_success = self.reason_code == 6
        success_event = fresh & accepted_success
        failed_terminal_event = fresh & ~accepted_success
        self.success_event_count += success_event.long()
        self.failure_event_count += failed_terminal_event.long()
        return dict(
            success=accepted_success,
            failure=terminated & ~accepted_success,
            terminated=terminated,
            truncated=external_cut & ~terminated,
            success_event=success_event,
            failed_terminal_event=failed_terminal_event,
        )


class LandingEvaluator:
    """Latch real support, executed unload, safe zero-wrench retention and fatal outcomes."""

    REASONS = (
        "",
        "fatal",
        "premature_estimated_handover",
        "contact_lost_during_unload",
        "retention_failed",
    )

    def __init__(self, n, device, support_s=0.12, unload_s=0.40, retention_s=1.0):
        """Allocate n physical-time/event rows on device; timers use the supplied SI durations."""
        self.n = n
        self.terminal_events = TerminalEvents(n, device)
        self.durations = (support_s, unload_s, retention_s)
        for name in ("elapsed_s", "support_s", "unload_s", "retention_s"):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.float64))
        for name in ("state", "samples", "failure_code", "last_sample"):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.long))
        for name in ("support_confirmed", "success", "failure"):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.bool))
        self.latest = 0

    def reset(self, ids, sample_id):
        """Fence selected rows at sample_id and clear their events, preserving all other rows."""
        self.terminal_events.reset(ids)
        for x in vars(self).values():
            if isinstance(x, torch.Tensor):
                x[ids] = 0
        self.last_sample[ids] = sample_id
        self.latest = max(self.latest, sample_id)

    def consume(self, sample_id, dt, truth, applied_terminal, applied_scale):
        """Consume one solved interval; repeated IDs are inert, reversed/skipped IDs are errors."""
        if sample_id < self.latest or sample_id > self.latest + 1:
            raise ValueError("Physics sample order reversed or skipped")
        fresh = self.last_sample < sample_id
        active = fresh & ~(self.success | self.failure)
        self.latest = sample_id
        self.last_sample[fresh] = sample_id
        self.samples[active] += 1
        self.elapsed_s[active] += dt
        previous = self.state.clone()
        support = active & (previous == 0)
        self.support_s[support & truth.safe] += dt
        self.support_s[support & ~truth.safe] = 0
        # Confirmation is current while flying: an old supported episode fragment cannot
        # authorize a later estimated handover after real support has been lost.
        self.support_confirmed[support] = (
            self.support_s[support] >= self.durations[0] - 1e-9
        )
        fatal = active & truth.fatal
        premature = active & applied_terminal & ~self.support_confirmed
        lost = active & ((previous == 1) | applied_terminal) & ~truth.contact
        retain_bad = active & (previous == 2) & (~truth.safe | (applied_scale > 1e-7))
        # Assign priority explicitly: fatal overrides every other candidate event in this interval.
        for flag, code in ((retain_bad, 4), (lost, 3), (premature, 2), (fatal, 1)):
            self.failure[flag] = True
            self.failure_code[flag] = code
        live = active & ~self.failure
        entered = live & (previous == 0) & applied_terminal & self.support_confirmed
        self.state[entered] = 1
        unloading = live & applied_terminal & ((previous == 1) | entered)
        self.unload_s[unloading] += dt
        finished = (
            unloading
            & (self.unload_s >= self.durations[1] - 1e-9)
            & (applied_scale <= 1e-7)
        )
        self.state[finished] = 2
        retain = live & (previous == 2)
        self.retention_s[retain] += dt
        self.success |= retain & (self.retention_s >= self.durations[2] - 1e-9)
        return dict(success=self.success.clone(), failure=self.failure.clone())
