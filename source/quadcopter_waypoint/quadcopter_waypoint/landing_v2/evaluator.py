"""Truth-only physical-time evaluation independent of estimated control handover."""

import torch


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
        """Allocate per-row physical-time state; no control component may read this object."""
        self.n = n
        self.durations = (support_s, unload_s, retention_s)
        for name in ("elapsed_s", "support_s", "unload_s", "retention_s"):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.float64))
        for name in ("state", "samples", "failure_code", "last_sample"):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.long))
        for name in ("support_confirmed", "success", "failure"):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.bool))
        self.latest = 0

    def reset(self, ids, sample_id):
        """Fence selected rows at current sample without changing any unselected timers."""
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
