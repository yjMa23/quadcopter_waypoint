"""Pure conditional arithmetic for a PX4 native HRT interval."""


def decision_interval_us(
    native_lower_us,
    setter_start_us,
    setter_done_us,
    query_done_us,
    interval_width_us,
):
    """Return an acceptable native interval, or ``None`` when inputs fail.

    All five arguments must be positive built-in integers. The setter and
    query timestamps must be ordered, and ``interval_width_us`` must meet the
    minimum width derived from the elapsed query time. The returned pair is
    ``(native_lower_us, native_lower_us + interval_width_us)``. This helper is
    limited to conditional offline arithmetic and has no side effects.
    """
    values = (
        native_lower_us,
        setter_start_us,
        setter_done_us,
        query_done_us,
        interval_width_us,
    )
    if any(type(value) is not int or value <= 0 for value in values):
        return None
    if not setter_start_us <= setter_done_us <= query_done_us:
        return None

    minimum_width_us = 5000 * (
        1 + (query_done_us - setter_start_us) // 4000000
    )
    if interval_width_us < minimum_width_us:
        return None
    return native_lower_us, native_lower_us + interval_width_us
