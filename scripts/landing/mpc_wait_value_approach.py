#!/usr/bin/env python3
"""Pure observed-state controller for bounded deck-relative approach and hold."""
from __future__ import annotations

import math


SETTINGS = {
    "mode": "APPROACH_ACQUISITION_V1", "standoff_m": 0.30,
    "max_descent_mps": 0.15, "max_lateral_accel_mps2": 1.5,
    "max_tilt_rad": 0.25, "max_age_s": 0.03,
    "position_gain_per_s2": 1.4, "velocity_gain_per_s": 1.8,
    "vertical_position_gain_per_s": 0.7, "vertical_velocity_gain_per_s": 1.2,
    "attitude_gain_per_s": 3.0,
}


def _vector(value, name):
    """Return a finite three-vector or reject the malformed measured field."""
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) for x in value)):
        raise ValueError(f"invalid {name}")
    return tuple(float(x) for x in value)


def _quaternion(value, name):
    """Return a normalized measured wxyz quaternion that is unit within 1e-5."""
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) for x in value)):
        raise ValueError(f"invalid {name}")
    norm = math.sqrt(sum(float(x) * float(x) for x in value))
    if abs(norm - 1.0) > 1e-5:
        raise ValueError(f"invalid {name}")
    return tuple(float(x) / norm for x in value)


def _rotate(q, v):
    """Rotate one body/deck vector into world coordinates using wxyz attitude."""
    w, x, y, z = q
    # Expanded q*v*q^-1 avoids a dependency and fixes the frame convention explicitly.
    return (
        (1 - 2 * (y*y + z*z))*v[0] + 2*(x*y - w*z)*v[1] + 2*(x*z + w*y)*v[2],
        2*(x*y + w*z)*v[0] + (1 - 2*(x*x + z*z))*v[1] + 2*(y*z - w*x)*v[2],
        2*(x*z - w*y)*v[0] + 2*(y*z + w*x)*v[1] + (1 - 2*(x*x + y*y))*v[2])


def _cross(a, b):
    """Return the right-handed cross product of two world vectors."""
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])


def _clip(value, limit):
    """Clamp a scalar symmetrically to a positive engineering limit."""
    return max(-limit, min(limit, value))


def _clip_xy(x, y, limit):
    """Scale an XY vector to a circular engineering bound without changing direction."""
    magnitude = math.hypot(x, y)
    scale = min(1.0, limit / magnitude) if magnitude else 1.0
    return x * scale, y * scale


def _second_order_estimate(history, offset_key, max_interval):
    """Estimate material-point acceleration when three causal intervals are usable.

    The result is diagnostic readiness, not a certified acceleration bound.  Limiting
    interval length and ratio avoids treating widely separated samples as predictive.
    """
    if len(history) < 3:
        return None
    times = [sample[0] for sample in history]
    dt0, dt1 = times[1] - times[0], times[2] - times[1]
    if (dt0 <= 1e-6 or dt1 <= 1e-6
            or max(dt0, dt1) > max_interval + 1e-12
            or max(dt0, dt1) / min(dt0, dt1) > 2.0):
        return None
    positions = []
    for _, state in history:
        offset_world = _rotate(state["q"], state[offset_key])
        positions.append(tuple(state["p"][i] + offset_world[i] for i in range(3)))
    v0 = tuple((positions[1][i] - positions[0][i]) / dt0 for i in range(3))
    v1 = tuple((positions[2][i] - positions[1][i]) / dt1 for i in range(3))
    return tuple(2.0 * (v1[i] - v0[i]) / (dt0 + dt1) for i in range(3))


class ObservedApproach:
    """Track a moving deck material point while holding a 0.30 m proxy gap.

    The controller accepts only arrived, timestamped measurements and returns a
    thrust plus FRD body-rate command.  It never grants COMMIT/WAIT legality and
    never calls the terminal solver.
    """

    def __init__(self, profile, settings=None):
        """Freeze model limits and optional registered gains for one acquisition."""
        self.settings = dict(SETTINGS)
        if settings is not None:
            if not isinstance(settings, dict) or set(settings) != set(SETTINGS):
                raise ValueError("approach settings must exactly match the registered schema")
            self.settings.update(settings)
        self.mass = float(profile["mass_kg"])
        self.max_thrust = self.mass * 9.81 * float(profile["max_thrust_weight_ratio"])
        self.max_rates = _vector(profile["max_body_rate_radps"], "body-rate limits")
        self.proxy = _vector(profile["proxy_contact_flu_m"], "proxy offset")
        if self.mass <= 0 or self.max_thrust <= 0 or any(x <= 0 for x in self.max_rates):
            raise ValueError("invalid frozen model limits")
        self._history = {"body": [], "deck": []}
        self._last_arrival = None
        self.calls = 0

    def state_receipt(self):
        """Return an alias-free, finite JSON snapshot of all decision state.

        The receipt includes immutable controller/model limits and the complete
        bounded measurement histories.  Reading it never advances or otherwise
        mutates the controller.
        """
        histories = {}
        for name in ("body", "deck"):
            histories[name] = [
                {"source_time_s": source,
                 "state": {key: list(value) for key, value in state.items()}}
                for source, state in self._history[name]
            ]
        return {"settings": dict(self.settings),
                "model_limits": {"mass_kg": self.mass,
                                 "max_thrust_n": self.max_thrust,
                                 "max_body_rate_radps": list(self.max_rates),
                                 "proxy_contact_flu_m": list(self.proxy)},
                "history": histories, "last_arrival_time_s": self._last_arrival,
                "calls": self.calls}

    def observe(self, observation, prior_control=None):
        """Validate one causal packet and return its bounded approach command."""
        if not isinstance(observation, dict) or observation.get("contact") is not False:
            raise ValueError("approach requires an explicit no-contact observation")
        source = observation.get("source_time_s")
        arrival = observation.get("arrival_time_s")
        age = observation.get("sensor_age_s")
        tick = observation.get("tick")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in (source, arrival, age)):
            raise ValueError("invalid observation timestamps")
        source, arrival, age = float(source), float(arrival), float(age)
        if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
            raise ValueError("invalid observation tick")
        if source < 0 or arrival < source or age < 0 or age > self.settings["max_age_s"]:
            raise ValueError("stale or future observation")
        if (not math.isclose(arrival - source, age, rel_tol=1e-9, abs_tol=1e-9)
                or not math.isclose(arrival, tick * .01, rel_tol=1e-9, abs_tol=1e-9)):
            raise ValueError("inconsistent observation age")
        if self._last_arrival is not None and arrival <= self._last_arrival:
            raise ValueError("reversed or duplicate arrival sample")

        offset = _vector(observation.get("target_offset_deck_m"), "target offset")
        measured = {}
        for name in ("body", "deck"):
            state = observation.get(name)
            if not isinstance(state, dict):
                raise ValueError(f"missing {name} state")
            measured[name] = {"p": _vector(state.get("p"), f"{name} position"),
                              "q": _quaternion(state.get("q"), f"{name} attitude"),
                              "v": _vector(state.get("v"), f"{name} velocity"),
                              "w": _vector(state.get("w"), f"{name} angular velocity")}
            history = self._history[name]
            if history and source <= history[-1][0]:
                raise ValueError("reversed or duplicate source sample")
        measured["body"]["material_offset"] = self.proxy
        measured["deck"]["material_offset"] = offset
        # Commit both histories only after the whole packet passes validation.
        for name in ("body", "deck"):
            history = self._history[name]
            history.append((source, measured[name]))
            if len(history) > 3:
                del history[0]
        self._last_arrival = arrival

        deck = measured["deck"]
        offset_world = _rotate(deck["q"], offset)
        target_p = tuple(deck["p"][i] + offset_world[i] for i in range(3))
        # Isaac bridge angular velocities are already expressed in world ENU.
        rotational_v = _cross(deck["w"], offset_world)
        target_v = tuple(deck["v"][i] + rotational_v[i] for i in range(3))
        deck_normal = _rotate(deck["q"], (0.0, 0.0, 1.0))
        reference_arm = tuple(offset_world[i] + self.settings["standoff_m"] * deck_normal[i]
                              for i in range(3))
        reference_p = tuple(deck["p"][i] + reference_arm[i] for i in range(3))
        reference_v = tuple(deck["v"][i] + _cross(deck["w"], reference_arm)[i]
                            for i in range(3))
        body = measured["body"]
        proxy_world = _rotate(body["q"], self.proxy)
        proxy_p = tuple(body["p"][i] + proxy_world[i] for i in range(3))
        proxy_rotational_v = _cross(body["w"], proxy_world)
        proxy_v = tuple(body["v"][i] + proxy_rotational_v[i] for i in range(3))
        error = tuple(reference_p[i] - proxy_p[i] for i in range(3))
        relative_v = tuple(reference_v[i] - proxy_v[i] for i in range(3))

        kp, kd = self.settings["position_gain_per_s2"], self.settings["velocity_gain_per_s"]
        ax, ay = _clip_xy(kp*error[0] + kd*relative_v[0],
                          kp*error[1] + kd*relative_v[1],
                          self.settings["max_lateral_accel_mps2"])
        desired_vz = max(-self.settings["max_descent_mps"],
                         min(self.settings["max_descent_mps"],
                             self.settings["vertical_position_gain_per_s"] *
                             error[2]))
        az = self.settings["vertical_velocity_gain_per_s"] * (relative_v[2] + desired_vz)

        # Small-angle FRD commands use measured roll/pitch; tilt is capped before rate control.
        q = body["q"]
        roll = math.atan2(2*(q[0]*q[1] + q[2]*q[3]), 1 - 2*(q[1]*q[1] + q[2]*q[2]))
        pitch = math.asin(_clip(2*(q[0]*q[2] - q[3]*q[1]), 1.0))
        yaw = math.atan2(2*(q[0]*q[3] + q[1]*q[2]),
                         1 - 2*(q[2]*q[2] + q[3]*q[3]))
        # Convert the bounded world acceleration into body FLU before attitude feedback.
        body_ax = math.cos(yaw) * ax + math.sin(yaw) * ay
        body_ay = -math.sin(yaw) * ax + math.cos(yaw) * ay
        desired_roll, desired_pitch = _clip_xy(
            -body_ay / 9.81, body_ax / 9.81, self.settings["max_tilt_rad"])
        gain = self.settings["attitude_gain_per_s"]
        # The measured quaternion is world<-FLU, while the actuator accepts FRD rates.
        rates_flu = [_clip(gain*(desired_roll-roll), self.max_rates[0]),
                     _clip(gain*(desired_pitch-pitch), self.max_rates[1]),
                     _clip(-gain*yaw, self.max_rates[2])]
        rates = [rates_flu[0], -rates_flu[1], -rates_flu[2]]
        thrust = max(0.0, min(self.max_thrust, self.mass * (9.81 + az)))
        self.calls += 1
        estimates = {name: _second_order_estimate(
            self._history[name], "material_offset", .05)
                     for name in ("body", "deck")}
        readiness = all(value is not None for value in estimates.values())
        return {"protocol": "OBSERVED_MODEL_APPROACH_V1", "status": "APPROACH_HOLD",
                "control": [thrust, *rates], "solver_called": False,
                "commit_legal": None, "wait_legal": None,
                "handover_status": "UNRESOLVED_EVIDENCE_DEPENDENT",
                "prediction_readiness": readiness, "actual_observation_age_s": age,
                "acceleration_bound_available": False,
                "diagnostic_material_acceleration_world_mps2": {
                    name: list(value) if value is not None else None
                    for name, value in estimates.items()},
                "reference": {"proxy_gap_m": self.settings["standoff_m"],
                              "max_descent_mps": self.settings["max_descent_mps"],
                              "target_material_point_world_m": list(target_p),
                              "target_material_velocity_world_mps": list(target_v),
                              "proxy_material_velocity_world_mps": list(proxy_v),
                              "lateral_acceleration_world_mps2": [ax, ay]},
                "provenance": {"state_source": "arrived_observation_only",
                               "source_time_s": source, "arrival_time_s": arrival,
                               "command_model": self.settings["mode"]}}
