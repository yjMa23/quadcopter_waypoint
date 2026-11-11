"""Bounded estimate-only authority handover; evaluation truth is deliberately absent."""

import torch


class Supervisor:
    """Confirm estimated support, unload and hold; never certify physical success."""

    FLYING, SUPPORT, UNLOADING, RETAIN = range(4)

    def __init__(self, n, device, support_s=0.12, unload_s=0.40):
        """Allocate independent authority state and continuous physical-time timers."""
        self.support_required, self.unload_duration = support_s, unload_s
        self.state = torch.zeros(n, device=device, dtype=torch.long)
        self.support_s = torch.zeros(n, device=device, dtype=torch.float64)
        self.unload_s = torch.zeros_like(self.support_s)
        self.recoveries = torch.zeros_like(self.state)
        self.aborted = torch.zeros(n, device=device, dtype=torch.bool)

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
        """Advance authority from estimated contact only; return newly unloading rows."""
        previous = self.state.clone()
        contact = estimate.contact_estimate & estimate.valid
        flight = previous < self.UNLOADING
        lost = flight & (previous == self.SUPPORT) & ~contact
        self.recoveries[lost] += 1
        self.aborted |= self.recoveries > 3
        self.support_s[flight & ~contact] = 0
        self.support_s[flight & contact] += dt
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
