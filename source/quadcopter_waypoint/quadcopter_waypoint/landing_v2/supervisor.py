"""Bounded estimate-only authority handover; evaluation truth is deliberately absent."""

import torch


class Supervisor:
    """Confirm estimated support, unload and hold; never certify physical success."""

    FLYING, SUPPORT, UNLOADING, RETAIN = range(4)
    NONE, SUPPORT_LOST, ESTIMATE_TIMEOUT = range(3)

    def __init__(self, n, device, support_s=0.12, unload_s=0.40):
        """Allocate independent authority state and continuous physical-time timers."""
        self.support_required, self.unload_duration = support_s, unload_s
        self.state = torch.zeros(n, device=device, dtype=torch.long)
        self.support_s = torch.zeros(n, device=device, dtype=torch.float64)
        self.unload_s = torch.zeros_like(self.support_s)
        self.recoveries = torch.zeros_like(self.state)
        self.aborted = torch.zeros(n, device=device, dtype=torch.bool)
        self.abort_reason = torch.zeros_like(self.state)
        self.loss_s = torch.zeros_like(self.support_s)
        self.invalid_s = torch.zeros_like(self.support_s)
        self.support_seen = torch.zeros_like(self.aborted)

    def reset(self, ids):
        """Reset only selected control histories, preserving all other rows."""
        for value in vars(self).values():
            if isinstance(value, torch.Tensor):
                value[ids] = 0

    @property
    def authority(self):
        """Return whether each actor action still controls flying references."""
        return (self.state < self.UNLOADING) & ~self.aborted

    @property
    def scale(self):
        """Return simulation-only smooth wrench unloading, distinct from PX4 motor control."""
        u = (self.unload_s / self.unload_duration).clamp(0, 1)
        return 1 - u * u * (3 - 2 * u)

    def step(self, estimate, dt):
        """Authorize after qualified dwell; debounce losses, never credit uncertain support time."""
        previous = self.state.clone()
        qualified = estimate.qualified_support
        valid = estimate.valid & (estimate.load_valid if estimate.load_valid is not None else estimate.valid)
        contact = valid & (qualified if qualified is not None else False)
        flight = (previous < self.UNLOADING) & ~self.aborted
        self.invalid_s[flight & ~valid] += dt
        self.invalid_s[valid] = 0
        invalid = flight & (self.invalid_s >= 0.12 - 1e-9)
        self.abort_reason[invalid] = self.ESTIMATE_TIMEOUT
        self.aborted |= invalid
        # Confirm a support episode after 40 ms. Raw touch edges do not represent a loss.
        self.loss_s[flight & self.support_seen & valid & ~contact] += dt
        self.loss_s[contact | ~valid] = 0
        lost = flight & self.support_seen & (self.loss_s >= 0.06 - 1e-9)
        self.recoveries[lost] += 1
        self.support_seen[lost] = False
        self.loss_s[lost] = 0
        self.abort_reason[self.recoveries > 3] = self.SUPPORT_LOST
        self.aborted |= self.recoveries > 3
        self.support_s[flight & ~contact] = 0
        self.support_s[flight & contact] += dt
        self.support_seen |= flight & (self.support_s >= 0.04 - 1e-9)
        self.state[flight & ~contact] = self.FLYING
        self.state[flight & contact] = self.SUPPORT
        entered = (
            flight
            & contact
            & (self.support_s >= self.support_required - 1e-9)
            & ~self.aborted
        )
        self.state[entered] = self.UNLOADING
        unloading = previous == self.UNLOADING
        self.unload_s[unloading] += dt
        self.state[unloading & (self.unload_s >= self.unload_duration - 1e-9)] = (
            self.RETAIN
        )
        # A bad handover has finite simulation disposal: complete the unload, let truth reject it.
        return entered
