"""Versioned physical-time support, actuator handover and retention evaluator."""

from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class LandingLifecycleCfg:
    """Continuous durations in seconds; no grace interval or contact filtering."""

    support_hold_s: float = 0.12
    unload_duration_s: float = 0.40
    retention_hold_s: float = 1.00


class LandingLifecycle:
    """Consume completed physics samples once per row; latch terminal events until reset."""

    FLYING, SUPPORT_CONFIRM, UNLOADING, RETAIN = range(4)
    FAILURE_REASONS = (
        "",
        "fatal_contact",
        "contact_lost_during_unload",
        "retention_failed",
    )

    def __init__(self, num_envs: int, device: str, cfg: LandingLifecycleCfg):
        """Allocate N independent SI-time states on device; all durations must be positive."""
        if num_envs <= 0 or any(
            not math.isfinite(v) or v <= 0 for v in vars(cfg).values()
        ):
            raise ValueError(
                "positive environment count and finite positive durations required"
            )
        self.num_envs, self.cfg = num_envs, cfg
        for name in (
            "elapsed_s",
            "support_s",
            "unload_s",
            "retention_s",
            "contact_s",
            "longest_contact_s",
        ):
            setattr(
                self, name, torch.zeros(num_envs, device=device, dtype=torch.float64)
            )
        for name in ("first_contact_s", "first_support_s", "confirmed_s"):
            setattr(
                self,
                name,
                torch.full(
                    (num_envs,), float("nan"), device=device, dtype=torch.float64
                ),
            )
        for name in ("stage", "samples", "failure_code"):
            setattr(self, name, torch.zeros(num_envs, device=device, dtype=torch.long))
        self.last_sample = torch.zeros(num_envs, device=device, dtype=torch.long)
        for name in ("success", "failure", "contact", "safe_contact", "fatal"):
            setattr(self, name, torch.zeros(num_envs, device=device, dtype=torch.bool))
        self._latest_sample = 0

    @property
    def unload_fraction(self) -> torch.Tensor:
        """Return elapsed handover fraction, capped at one, for applied-wrench scaling."""
        return (self.unload_s / self.cfg.unload_duration_s).clamp(0, 1)

    def reset(self, env_ids: torch.Tensor, sample_id: int) -> None:
        """Clear only selected rows and fence off all samples completed before reset."""
        if sample_id < self._latest_sample:
            raise ValueError("reset sample order precedes consumed physics")
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                value[env_ids] = (
                    float("nan")
                    if name in ("first_contact_s", "first_support_s", "confirmed_s")
                    else 0
                )
        self.last_sample[env_ids] = sample_id
        self._latest_sample = sample_id

    def snapshot(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Clone selected terminal data so later resets cannot overwrite episode evidence."""
        result = {
            name: value[env_ids].clone()
            for name, value in vars(self).items()
            if isinstance(value, torch.Tensor)
        }
        result["unload_fraction"] = self.unload_fraction[env_ids].clone()
        return result

    def update(
        self,
        sample_id: int,
        dt: float,
        contact: torch.Tensor,
        safe_contact: torch.Tensor,
        fatal: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Consume one completed dt-second interval; duplicates do nothing, reverse IDs fail."""
        if sample_id < self._latest_sample:
            raise ValueError("physics sample order reversed")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("physics dt must be finite and positive")
        for flag in (contact, safe_contact, fatal):
            if flag.shape != (self.num_envs,) or flag.dtype != torch.bool:
                raise ValueError("physics predicates must be N boolean rows")
        fresh = self.last_sample < sample_id
        self._latest_sample = sample_id
        self.last_sample[fresh] = sample_id
        active = fresh & ~(self.success | self.failure)
        self.samples[active] += 1
        self.elapsed_s[active] += dt
        self.contact[fresh], self.safe_contact[fresh], self.fatal[fresh] = (
            contact[fresh],
            safe_contact[fresh],
            fatal[fresh],
        )
        first = active & contact & torch.isnan(self.first_contact_s)
        self.first_contact_s[first] = self.elapsed_s[first]
        self.contact_s[active & contact] += dt
        self.contact_s[active & ~contact] = 0
        self.longest_contact_s = torch.maximum(self.longest_contact_s, self.contact_s)
        previous = self.stage.clone()
        # Fatal wins before stage transitions, including the potential final success sample.
        self.failure[active & fatal] = True
        self.failure_code[active & fatal] = 1
        unload_lost = active & ~fatal & (previous == self.UNLOADING) & ~contact
        retain_lost = active & ~fatal & (previous == self.RETAIN) & ~safe_contact
        self.failure[unload_lost | retain_lost] = True
        self.failure_code[unload_lost], self.failure_code[retain_lost] = 2, 3
        live = active & ~self.failure
        flying = live & (previous <= self.SUPPORT_CONFIRM)
        self.stage[flying & ~contact] = self.FLYING
        self.stage[flying & contact] = self.SUPPORT_CONFIRM
        self.support_s[flying & ~safe_contact] = 0
        self.support_s[flying & safe_contact] += dt
        supported = flying & (self.support_s >= self.cfg.support_hold_s - 1e-10)
        self.support_s[supported] = self.cfg.support_hold_s
        self.first_support_s[supported] = self.elapsed_s[supported]
        self.stage[supported] = self.UNLOADING
        unloading = live & (previous == self.UNLOADING)
        self.unload_s[unloading] += dt
        unloaded = unloading & (self.unload_s >= self.cfg.unload_duration_s - 1e-10)
        self.unload_s[unloaded] = self.cfg.unload_duration_s
        self.stage[unloaded] = self.RETAIN
        # Masks use the incoming stage: the last unload interval cannot also be a retention interval.
        retaining = live & (previous == self.RETAIN) & safe_contact
        self.retention_s[retaining] += dt
        confirmed = retaining & (self.retention_s >= self.cfg.retention_hold_s - 1e-10)
        self.retention_s[confirmed] = self.cfg.retention_hold_s
        self.success[confirmed] = True
        self.confirmed_s[confirmed] = self.elapsed_s[confirmed]
        return self.snapshot(torch.arange(self.num_envs, device=contact.device))
