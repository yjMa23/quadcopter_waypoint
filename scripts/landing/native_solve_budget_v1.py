"""Fail-closed native physics solve reservation receipts for isolated workers."""

import json
import math
import os


class NativeSolveBudget:
    """Reserve and complete at most ``max_native_solves`` validated physics steps."""

    def __init__(self, max_native_solves, write_receipt, stop_worker):
        """Initialize the exact limit, receipt writer, and process-stop callback."""
        if type(max_native_solves) is not int:
            raise TypeError("max_native_solves must be an integer")
        if max_native_solves <= 0:
            raise ValueError("max_native_solves must be positive")
        self.limit = max_native_solves
        self.write_receipt = write_receipt
        self.stop_worker = stop_worker
        self.reserved = 0
        self.completed = 0
        self.subscriptions = []
        self._pending_dt = None
        self._installed = False

    def install(self, interface):
        """Register and retain one pre-step and one post-step subscription."""
        if self._installed:
            return
        self.subscriptions.append(
            interface.subscribe_physics_on_step_events(self.pre, True, 0)
        )
        self.subscriptions.append(
            interface.subscribe_physics_on_step_events(self.post, False, 0)
        )
        self._installed = True
        self._installed = True

    def _record(self, event, dt, reason=None):
        """Write one receipt with stable counters and a JSON-safe time step."""
        safe_dt = None
        if type(dt) in (int, float) and not isinstance(dt, bool) and math.isfinite(dt):
            safe_dt = float(dt)
        record = {
            "event": event,
            "reserved": self.reserved,
            "completed": self.completed,
            "limit": self.limit,
            "dt": safe_dt,
        }
        if reason is not None:
            record["reason"] = reason
        self.write_receipt(record)

    def _deny(self, dt, reason):
        """Attempt denial evidence, then stop the worker regardless of writer failure."""
        try:
            self._record("denied", dt, reason)
        except BaseException:
            pass
        self.stop_worker(75)
        raise RuntimeError("stop_worker returned after native solve denial")

    def _valid_dt(self, dt):
        """Return whether ``dt`` is a finite numeric 0.01-second physics step."""
        return (
            type(dt) in (int, float)
            and not isinstance(dt, bool)
            and math.isfinite(dt)
            and math.isclose(float(dt), 0.01, rel_tol=0.0, abs_tol=1e-9)
        )

    def pre(self, dt):
        """Validate and durably reserve one solve before control returns to PhysX."""
        if not self._valid_dt(dt):
            self._deny(dt, "invalid_dt")
        if self.reserved != self.completed:
            self._deny(dt, "inconsistent_counts")
        if self._pending_dt is not None:
            self._deny(dt, "outstanding_reservation")
        if self.reserved >= self.limit:
            self._deny(dt, "solve_cap_reached")
        self.reserved += 1
        self._pending_dt = float(dt)
        try:
            self._record("reserve", dt)
        except BaseException:
            self._deny(dt, "reserve_receipt_failure")

    def post(self, dt):
        """Validate and durably complete the matching pending solve reservation."""
        if not self._valid_dt(dt):
            self._deny(dt, "invalid_dt")
        if self._pending_dt is None:
            self._deny(dt, "missing_reservation")
        if self.reserved != self.completed + 1:
            self._deny(dt, "inconsistent_counts")
        if float(dt) != self._pending_dt:
            self._deny(dt, "reservation_dt_mismatch")
        self.completed += 1
        self._pending_dt = None
        try:
            self._record("complete", dt)
        except BaseException:
            self._deny(dt, "complete_receipt_failure")


def create_worker_guard(path, max_native_solves):
    """Create an exclusive durable receipt guard inside an isolated landing worker."""
    if os.environ.get("LANDING_V2_WORKER") != "1":
        raise RuntimeError("native solve guard requires an isolated landing worker")
    fd = os.open(os.fspath(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)

    def write_receipt(record):
        """Append one complete JSONL record and sync it before callback return."""
        data = (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode()
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("receipt write made no progress")
            view = view[written:]
        os.fsync(fd)

    def stop_worker(code):
        """Terminate only the current isolated worker process on denial."""
        os._exit(code)

    return NativeSolveBudget(max_native_solves, write_receipt, stop_worker)
