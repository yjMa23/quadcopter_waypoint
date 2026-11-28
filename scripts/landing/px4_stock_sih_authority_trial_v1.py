#!/usr/bin/env python3
"""Define the inert software contract for a future stock-PX4 SIH trial."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping


REQUIRED_EVIDENCE = (
    "private_namespace",
    "pins_match",
    "epoch_match",
    "normal_mode_ack",
    "normal_arm_ack",
    "native_offboard",
    "native_armed",
    "causal_reference",
    "native_controller_consumed",
    "native_actuator_response",
    "measured_response",
    "within_registered_envelope",
    "terminal_cleanup",
    "budget_ok",
)


class TrialBudget:
    """Track exact spend-before-effect counts against a monotonic deadline.

    Args:
        limits: Nonempty mapping from nonempty operation names to exact,
            nonnegative integer limits.
        deadline_ns: Positive exact integer monotonic deadline in nanoseconds.

    The caller must invoke :meth:`spend` before its corresponding side effect.
    Failed reservations never change a counter.
    """

    def __init__(self, limits: Mapping[str, int], deadline_ns: int) -> None:
        if not isinstance(limits, Mapping) or not limits:
            raise ValueError("limits must be a nonempty mapping")
        if type(deadline_ns) is not int:
            raise TypeError("deadline_ns must be an exact integer")
        if deadline_ns <= 0:
            raise ValueError("deadline_ns must be positive")
        checked: dict[str, int] = {}
        for kind, limit in limits.items():
            if type(kind) is not str or not kind:
                raise ValueError("budget kinds must be nonempty strings")
            if type(limit) is not int:
                raise TypeError("budget limits must be exact integers")
            if limit < 0:
                raise ValueError("budget limits must be nonnegative")
            checked[kind] = limit
        self.limits = checked
        self.deadline_ns = deadline_ns
        self.spent = {kind: 0 for kind in checked}

    def spend(self, kind: str, count: int, now_ns: int) -> int:
        """Reserve ``count`` operations and return the new cumulative spend.

        Args:
            kind: A kind declared in ``limits``.
            count: Positive exact integer number of operations.
            now_ns: Exact integer monotonic time strictly before the deadline.

        Returns:
            The cumulative integer spend for ``kind``.

        Raises:
            TypeError: An integer argument is not an exact ``int``.
            ValueError: The kind/count/time is invalid.
            RuntimeError: The deadline or limit would be exhausted.
        """
        if type(kind) is not str or kind not in self.limits:
            raise ValueError("unknown budget kind")
        if type(count) is not int or type(now_ns) is not int:
            raise TypeError("count and now_ns must be exact integers")
        if count <= 0:
            raise ValueError("count must be positive")
        if now_ns < 0:
            raise ValueError("now_ns must be nonnegative")
        if now_ns >= self.deadline_ns:
            raise RuntimeError("trial deadline exhausted")
        proposed = self.spent[kind] + count
        if proposed > self.limits[kind]:
            raise RuntimeError("budget limit exhausted")
        self.spent[kind] = proposed
        return proposed


def evidence_complete(record: object) -> bool:
    """Return whether every frozen native observation is explicitly ``True``.

    Args:
        record: Prospective evidence mapping; extra fields do not authorize or
            compensate for a missing required observation.

    Returns:
        ``True`` only when all fourteen required values have exact bool value
        ``True``. Invalid and absent observations return ``False``.
    """
    return isinstance(record, Mapping) and all(
        type(record.get(field)) is bool and record[field] is True
        for field in REQUIRED_EVIDENCE
    )


def main(argv: list[str] | None = None) -> int:
    """Report the inert contract; never launch or authorize native execution.

    Args:
        argv: Optional command-line arguments.

    Returns:
        Zero for the inert checker report and two for every other mode.

    The native owner adapter is intentionally absent from this candidate.
    Consequently even explicit ``--execute`` fails closed without touching a
    registration, receipt, output path, process, namespace, network, or device.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--checker", action="store_true", help="print inert contract status")
    modes.add_argument("--execute", action="store_true", help="owner-only future mode (blocked)")
    args = parser.parse_args(argv)
    status = {
        "status": "INERT" if args.checker else "BLOCKED",
        "native_execution": False,
        "reason": "native owner adapter and separately registered one-shot trial are absent",
    }
    print(json.dumps(status, sort_keys=True))
    return 0 if args.checker else 2


if __name__ == "__main__":
    raise SystemExit(main())
