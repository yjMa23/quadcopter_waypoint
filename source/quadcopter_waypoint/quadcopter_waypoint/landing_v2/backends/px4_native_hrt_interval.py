"""Pure conditional arithmetic for a PX4 native HRT interval."""


def decision_interval_us(
    sample_us,
    query_begin_ns,
    query_end_ns,
    decision_ns,
    max_width_us,
):
    """Return a capped interval for a native sample, or ``None`` if invalid.

    All arguments must be positive built-in integers. ``query_begin_ns``,
    ``query_end_ns``, and ``decision_ns`` are ordered host-nanosecond
    timestamps. The required width is derived from the time between query
    start and decision; ``max_width_us`` is only an upper bound and never
    expands the returned interval. This helper performs offline arithmetic
    and has no side effects.
    """
    values = (
        sample_us,
        query_begin_ns,
        query_end_ns,
        decision_ns,
        max_width_us,
    )
    if any(type(value) is not int or value <= 0 for value in values):
        return None
    if not query_begin_ns <= query_end_ns <= decision_ns:
        return None

    required_width_us = 5000 * (
        1 + (decision_ns - query_begin_ns) // 4000000
    )
    if max_width_us < required_width_us:
        return None
    return sample_us, sample_us + required_width_us
