"""Standalone causal timestamp admission for externally witnessed PX4 HRT."""


class NativeHrtGate:
    """Track timestamp evidence within explicit, never-reused epochs."""

    _STREAMS = frozenset(("status", "attitude", "position"))

    def __init__(self):
        """Initialize a gate without an active epoch or accepted evidence."""
        self._used_epochs = set()
        self._epoch = None
        self._reset_epoch_state()

    def _reset_epoch_state(self):
        """Clear all evidence and fault state for an explicit epoch change."""
        self._samples = {}
        self._source_high_water = {}
        self._receipt_high_water = None
        self._fault = False
        self._witness = None

    def _latch_fault(self):
        """Invalidate cached evidence after a causal timestamp regression."""
        self._fault = True
        self._samples.clear()

    def start_epoch(self, epoch):
        """Start a new epoch identified by a nonempty exact string.

        Args:
            epoch: Unique epoch identifier that must never have been used.

        Returns:
            None.

        Raises:
            ValueError: If the identifier is invalid or was previously used.
        """
        if type(epoch) is not str or not epoch or epoch in self._used_epochs:
            raise ValueError("epoch must be a nonempty, never-reused string")
        self._used_epochs.add(epoch)
        self._epoch = epoch
        self._reset_epoch_state()

    def ingest(self, epoch, stream, source_us, receipt_ns, valid=True):
        """Observe monotonic timestamps and cache fresh, valid stream evidence.

        Args:
            epoch: Active epoch identifier.
            stream: One of status, attitude, or position.
            source_us: Positive native source timestamp in microseconds.
            receipt_ns: Positive global receipt timestamp in nanoseconds.
            valid: Exact boolean indicating whether evidence may be cached.

        Returns:
            True only when a valid sample is accepted into the cache.
        """
        if (
            type(epoch) is not str
            or epoch != self._epoch
            or self._epoch is None
            or self._fault
            or type(stream) is not str
            or stream not in self._STREAMS
            or type(source_us) is not int
            or source_us <= 0
            or type(receipt_ns) is not int
            or receipt_ns <= 0
            or type(valid) is not bool
        ):
            return False

        previous_source = self._source_high_water.get(stream)
        if (
            (previous_source is not None and source_us < previous_source)
            or (self._receipt_high_water is not None and receipt_ns < self._receipt_high_water)
        ):
            self._latch_fault()
            return False
        duplicate = (
            source_us == previous_source or receipt_ns == self._receipt_high_water
        )
        # Observed highs advance independently even when the other timestamp is a
        # duplicate, while accepted samples retain only fresh, valid evidence.
        self._source_high_water[stream] = source_us
        self._receipt_high_water = receipt_ns
        if duplicate:
            return False
        if not valid:
            self._samples.pop(stream, None)
            return False
        self._samples[stream] = (source_us, receipt_ns)
        return True

    def ready(
        self,
        epoch,
        now_ns,
        native_lower_us,
        native_upper_us,
        max_native_age_us,
        max_receipt_age_ns,
        max_pose_skew_us,
        max_clock_width_us,
    ):
        """Check cached evidence against an external decision-time witness.

        Args:
            epoch: Active epoch identifier.
            now_ns: Positive decision receipt time in nanoseconds.
            native_lower_us: Positive lower bound of witnessed native HRT.
            native_upper_us: Positive upper bound of witnessed native HRT.
            max_native_age_us: Exact per-stream native-age limits.
            max_receipt_age_ns: Exact per-stream receipt-age limits.
            max_pose_skew_us: Nonnegative attitude/position source skew limit.
            max_clock_width_us: Nonnegative native witness width limit.

        Returns:
            True only when the witness and every cached stream meet all limits.
        """
        if (
            type(epoch) is not str
            or epoch != self._epoch
            or self._epoch is None
            or self._fault
        ):
            return False
        positive_times = (now_ns, native_lower_us, native_upper_us)
        if any(type(value) is not int or value <= 0 for value in positive_times):
            return False
        if not self._valid_age_map(max_native_age_us) or not self._valid_age_map(
            max_receipt_age_ns
        ):
            return False
        if (
            type(max_pose_skew_us) is not int
            or max_pose_skew_us < 0
            or type(max_clock_width_us) is not int
            or max_clock_width_us < 0
        ):
            return False
        if native_lower_us > native_upper_us:
            return False

        witness = (now_ns, native_lower_us, native_upper_us)
        if self._witness is not None and any(
            current < previous for current, previous in zip(witness, self._witness)
        ):
            self._latch_fault()
            return False
        self._witness = witness

        if self._samples.keys() != self._STREAMS:
            return False
        if native_upper_us - native_lower_us > max_clock_width_us:
            return False

        for stream, (source_us, receipt_ns) in self._samples.items():
            if source_us > native_lower_us:
                return False
            if native_upper_us - source_us > max_native_age_us[stream]:
                return False
            if receipt_ns > now_ns or now_ns - receipt_ns > max_receipt_age_ns[stream]:
                return False
        return (
            abs(self._samples["attitude"][0] - self._samples["position"][0])
            <= max_pose_skew_us
        )

    @classmethod
    def _valid_age_map(cls, value):
        """Return whether a dict provides exact nonnegative limits for all streams."""
        return (
            type(value) is dict
            and value.keys() == cls._STREAMS
            and all(type(limit) is int and limit >= 0 for limit in value.values())
        )
