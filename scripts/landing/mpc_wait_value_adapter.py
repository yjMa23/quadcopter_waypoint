#!/usr/bin/env python3
"""Stdlib-only external MPC/Isaac bridge for the M1 COMMIT/WAIT experiment."""

from __future__ import annotations

import json
import math
import os
import selectors
import time
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Callable, Iterable, Sequence


def _vec3(value: Iterable[float]) -> tuple[float, float, float]:
    """Validate and return a finite three-vector."""
    result = tuple(float(x) for x in value)
    if len(result) != 3 or not all(math.isfinite(x) for x in result):
        raise ValueError("expected three finite values")
    return result  # type: ignore[return-value]


def enu_to_ned(vec: Iterable[float]) -> tuple[float, float, float]:
    """Convert an ENU vector to NED."""
    x, y, z = _vec3(vec)
    return y, x, -z


def flu_to_frd(vec: Iterable[float]) -> tuple[float, float, float]:
    """Convert an FLU body vector to FRD."""
    x, y, z = _vec3(vec)
    return x, -y, -z


def rotation_enu_flu_to_ned_frd(rotation: Sequence[Sequence[float]]) -> list[list[float]]:
    """Convert R_ENU<-FLU to R_NED<-FRD using S R D."""
    rows = [list(_vec3(row)) for row in rotation]
    if len(rows) != 3:
        raise ValueError("expected a 3x3 rotation")
    s = ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
    d = (1.0, -1.0, -1.0)
    return [[sum(s[i][k] * rows[k][j] for k in range(3)) * d[j]
             for j in range(3)] for i in range(3)]


def advance_wait_ticks(callback: Callable[[], object], physics_dt_s: float,
                       wait_period_s: float) -> None:
    """Invoke one external feedback/advance callback per exact WAIT tick."""
    if not callable(callback) or not all(math.isfinite(x) and x > 0.0
                                         for x in (physics_dt_s, wait_period_s)):
        raise ValueError("callback and positive finite periods are required")
    ratio = wait_period_s / physics_dt_s
    ticks = round(ratio)
    if not math.isclose(ratio, ticks, rel_tol=0.0, abs_tol=1e-12) or ticks <= 0:
        raise ValueError("WAIT period must be a positive integral tick count")
    for _ in range(ticks):
        callback()


@dataclass(frozen=True)
class DecisionToken:
    """Bind a decision to one MPC generation and observation time."""
    generation: int
    time_s: float


class TokenGate:
    """Provide idempotent query and single-use, non-stale decision acceptance."""
    def __init__(self) -> None:
        """Initialize a gate with no open or consumed candidate."""
        self._current: DecisionToken | None = None
        self._consumed: set[DecisionToken] = set()

    def query(self, generation: int, time_s: float) -> DecisionToken:
        """Return the same token for repeated queries of the current candidate."""
        token = DecisionToken(int(generation), float(time_s))
        if token.time_s < 0.0 or not math.isfinite(token.time_s):
            raise ValueError("invalid candidate time")
        if self._current and token.generation < self._current.generation:
            raise RuntimeError("stale generation")
        if self._current and token != self._current and (
                token.generation <= self._current.generation or token.time_s <= self._current.time_s):
            raise RuntimeError("regressed or conflicting candidate")
        self._current = token
        return token

    def consume(self, token: DecisionToken) -> None:
        """Accept only the exact current token once."""
        if token != self._current:
            raise RuntimeError("stale decision token")
        if token in self._consumed:
            raise RuntimeError("replayed decision token")
        self._consumed.add(token)


class NumericalSession:
    """Keep one native solver and its accepted external observation clock alive per reset."""

    def __init__(self, executable, stderr):
        """Start the registered executable with separate protocol and solver diagnostic streams."""
        self.process = subprocess.Popen([str(executable)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=stderr, bufsize=0)
        self.failed = False
        self.binary_sha256 = sha256(Path(executable).read_bytes()).hexdigest()
        self.transcript = sha256()
        self.last_tick = None

    def state_receipt(self):
        """Bind the session binary and actual accepted IO history for deterministic prefix replay."""
        return dict(binary_sha256=self.binary_sha256, last_tick=self.last_tick,
                    accepted_transcript_sha256=self.transcript.hexdigest(), failed=self.failed)

    def __enter__(self):
        """Return this single-owner session until the surrounding episode exits."""
        return self

    def __exit__(self, exc_type, exc, traceback):
        """End the native session through EOF; reap unresponsive children on every exit."""
        try:
            self.process.stdin.close()
        finally:
            try:
                rc = self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                rc = self.process.wait()
            finally:
                self.process.stdout.close()
        if rc and exc is None and not self.failed:
            raise RuntimeError(f"native MPC exited with status {rc}")

    def observe(self, observation, prior_control):
        """Submit one arrived packet and the applied prior input; return its one native response."""
        if self.failed:
            raise RuntimeError("numerical session already failed")
        message = dict(op="observe", observation=observation, previous_control=prior_control)
        payload = (json.dumps(message, allow_nan=False, separators=(",", ":")) + "\n").encode()
        stream = self.process.stdin
        # A concurrent request cannot share this private process. Its wire emits one bounded line.
        try:
            stream.write(payload)
            stream.flush()
            deadline = time.monotonic() + 8.
            buf = bytearray()
            with selectors.DefaultSelector() as poll:
                poll.register(self.process.stdout, selectors.EVENT_READ)
                while not buf.endswith(b"\n"):
                    if not poll.select(max(0., deadline-time.monotonic())):
                        raise TimeoutError("native MPC response deadline")
                    chunk = os.read(self.process.stdout.fileno(), 8192)
                    if not chunk or len(buf)+len(chunk) > 65536:
                        raise RuntimeError("native MPC protocol truncated or oversized")
                    buf.extend(chunk)
            result = json.loads(buf)
            if "error" in result:
                raise RuntimeError(result["error"])
            if (result["protocol"] != "ISAAC089_NUMERICAL_V1" or result["tick"] != observation["tick"]
                    or result["commit_legal"] is not None or result["wait_legal"] is not None):
                raise RuntimeError("unexpected observed solver response")
            if self.last_tick != result["tick"]:
                # Duplicate native queries are idempotent. Hash input/output once per accepted tick.
                self.transcript.update(json.dumps([message, result], sort_keys=True, allow_nan=False,
                                                  separators=(",", ":")).encode() + b"\n")
                self.last_tick = result["tick"]
            return result
        except BaseException:
            self.failed = True
            raise
