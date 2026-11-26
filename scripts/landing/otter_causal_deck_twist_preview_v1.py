"""Causal deck-twist preview wrapper with no runtime-library imports."""

import dataclasses
import math
import numbers


def _scalar(value, name):
    """Return a finite real scalar, rejecting booleans and tensor-like values."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real non-boolean scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _vector(value, name):
    """Return an immutable finite three-vector from a plain sequence."""
    if isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError(f"{name} must contain exactly three scalars")
    return tuple(_scalar(component, name) for component in value)


def preview_vector(latest, previous, dt_s, age_s):
    """Extrapolate a three-vector by causal sample interval and packet age."""
    latest = _vector(latest, "latest")
    previous = _vector(previous, "previous")
    dt_s = _scalar(dt_s, "dt_s")
    age_s = _scalar(age_s, "age_s")
    if not 0.0 < dt_s <= 0.030001 or not 0.0 <= age_s <= 0.030001:
        raise ValueError("preview timing is outside the admitted causal window")
    scale = age_s / dt_s
    return tuple(current + scale * (current - old)
                 for current, old in zip(latest, previous))


class TwistPreviewHistory:
    """Hold immutable causal samples and return previewed deck twists when primed."""

    def __init__(self):
        """Create empty causal history."""
        self.reset()

    def reset(self):
        """Clear all retained immutable sample copies."""
        self._samples = ()

    def update(self, stamp, age, valid, velocity, omega):
        """Consume one packet and return ``(velocity, omega, used)``.

        Invalid, stale, non-finite, backward, or gapped input clears prior state.
        Two distinct samples prime the predictor; the third can be previewed.
        """
        try:
            stamp = _scalar(stamp, "stamp")
            age = _scalar(age, "age")
            velocity = _vector(velocity, "velocity")
            omega = _vector(omega, "omega")
        except (TypeError, ValueError):
            self.reset()
            return velocity, omega, False
        if type(valid) is not bool or not valid or not 0.0 <= age <= 0.030001:
            self.reset()
            return velocity, omega, False
        if self._samples and stamp == self._samples[-1][0]:
            return velocity, omega, False
        if self._samples:
            dt_s = stamp - self._samples[-1][0]
            if not 0.0 < dt_s <= 0.030001:
                self.reset()
        sample = (stamp, velocity, omega)
        if len(self._samples) < 2:
            self._samples = (*self._samples, sample)
            return velocity, omega, False
        previous = self._samples[-1]
        self._samples = (previous, sample)
        return (preview_vector(velocity, previous[1], stamp - previous[0], age),
                preview_vector(omega, previous[2], stamp - previous[0], age), True)


class DeckTwistPreviewPlanner:
    """Delegate planning after applying an authority-gated causal deck preview."""

    def __init__(self, base, authority_getter):
        """Wrap ``base`` and obtain fresh supervisor authority for every step."""
        if not callable(authority_getter):
            raise TypeError("authority_getter must be callable")
        self._base = base
        self._authority_getter = authority_getter
        self.reset_preview()

    def reset_preview(self):
        """Clear cross-slot history and reset integer evidence counters."""
        self._history = TwistPreviewHistory()
        self.preview_use_count = 0
        self.preview_fallback_count = 0

    @property
    def model(self):
        """Return the delegated planner model."""
        return self._base.model

    @model.setter
    def model(self, value):
        """Assign the delegated planner model used by profile configuration."""
        self._base.model = value

    @property
    def descent_decoupled(self):
        """Return the delegated coupled-descent decision."""
        return self._base.descent_decoupled

    @descent_decoupled.setter
    def descent_decoupled(self, value):
        """Assign the delegated coupled-descent decision without overriding it."""
        self._base.descent_decoupled = value

    def __getattr__(self, name):
        """Forward other read access to the admitted planner."""
        return getattr(self._base, name)

    @staticmethod
    def _tensor(tensor, shape, name, boolean=False, finite=True):
        """Extract an exactly shaped detached tensor after scalar type checks."""
        if getattr(tensor, "shape", None) != shape:
            raise ValueError(f"{name} must have shape {shape}")
        value = tensor.detach().tolist()
        flat = value[0] if len(shape) == 2 else value
        if boolean:
            if any(type(item) is not bool for item in flat):
                raise TypeError(f"{name} must be boolean")
        elif finite:
            tuple(_scalar(item, name) for item in flat)
        elif any(isinstance(item, bool) or not isinstance(item, numbers.Real)
                 for item in flat):
            raise TypeError(f"{name} must contain real non-boolean scalars")
        return flat

    def step(self, action, estimate, memory, dt_s, now_s):
        """Validate inputs, optionally preview twist, and call the base exactly once."""
        self._tensor(action, (1, 4), "action")
        deck = estimate.deck
        velocity = self._tensor(deck.v_w, (1, 3), "deck velocity", finite=False)
        omega = self._tensor(deck.omega_w, (1, 3), "deck omega", finite=False)
        stamp = self._tensor(estimate.sample_time_s, (1,), "sample time", finite=False)[0]
        age = self._tensor(estimate.age_s, (1,), "sample age", finite=False)[0]
        valid = self._tensor(estimate.valid, (1,), "valid", boolean=True)[0]
        authority = self._tensor(self._authority_getter(), (1,), "authority", boolean=True)[0]
        now = _scalar(now_s, "now_s")

        # Future or unavailable estimates must never seed later causal prediction.
        if not authority or not valid or stamp > now + 1e-8:
            self._history.reset()
            self.preview_fallback_count += 1
            return self._base.step(action, estimate, memory, dt_s, now_s)
        velocity, omega, used = self._history.update(stamp, age, valid, velocity, omega)
        if not used:
            self.preview_fallback_count += 1
            return self._base.step(action, estimate, memory, dt_s, now_s)
        preview_deck = dataclasses.replace(
            deck, v_w=deck.v_w.new_tensor([velocity]),
            omega_w=deck.omega_w.new_tensor([omega]))
        preview_estimate = dataclasses.replace(estimate, deck=preview_deck)
        self.preview_use_count += 1
        return self._base.step(action, preview_estimate, memory, dt_s, now_s)
