"""In-memory regressions for the bounded ULog v1 witness parser."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import struct
import unittest


SCRIPT = Path(__file__).parents[2] / "scripts/landing/px4_sih_ulog_witness_v1.py"
SPEC = importlib.util.spec_from_file_location("ulog_witness", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def message(kind: str, payload: bytes) -> bytes:
    """Frame one synthetic ULog message."""
    return struct.pack("<HB", len(payload), ord(kind)) + payload


def fixture(extra: bytes = b"") -> bytes:
    """Build a deterministic typed B/F/A/D fixture entirely in memory."""
    raw = b"ULog\x01\x12\x35\x01" + struct.pack("<Q", 42) + message("B", bytes(40))
    schemas = [("vehicle_local_position", "uint64_t timestamp;float x;"),
               ("actuator_armed", "uint64_t timestamp;bool armed;"),
               ("actuator_motors", "uint64_t timestamp;float[2] control;")]
    for msg_id, (name, schema) in enumerate(schemas, 1):
        raw += message("F", f"{name}:{schema}".encode())
        raw += message("A", struct.pack("<BH", 0, msg_id) + name.encode())
    raw += message("D", struct.pack("<HQf", 1, 10, 1.0))
    raw += message("D", struct.pack("<HQB", 2, 11, 1))
    raw += message("D", struct.pack("<HQ2f", 3, 12, 0.0, 0.5))
    return raw + extra


def padding_fixture(formats: list[tuple[str, str]], topic: str, data: bytes) -> bytes:
    """Build a synthetic stream for one topic and its optional nested formats."""
    raw = fixture()[:16] + message("B", bytes(40))
    for name, schema in formats:
        raw += message("F", f"{name}:{schema}".encode())
    raw += message("A", struct.pack("<BH", 0, 9) + topic.encode())
    return raw + message("D", struct.pack("<H", 9) + data)


class NonSeekableBytes:
    """Expose reads and consumed bytes without seek support."""

    def __init__(self, data: bytes) -> None:
        """Store the byte source and initialize its read cursor."""
        self.data = data
        self.position = 0

    def read(self, size: int) -> bytes:
        """Return at most size bytes and record physical consumption."""
        result = self.data[self.position:self.position + size]
        self.position += len(result)
        return result


class ScanTests(unittest.TestCase):
    """Exercise successful decoding and fail-closed boundaries."""

    def test_typed_success(self) -> None:
        """Decode timestamps and authorized typed observations."""
        report = MODULE.scan_ulog(io.BytesIO(fixture()))
        self.assertEqual("PASS", report["structural_status"])
        self.assertEqual(1, report["topics"]["actuator_armed"]["armed_true_samples"])
        self.assertEqual(1, report["topics"]["actuator_motors"]["nonzero_samples"])
        self.assertEqual(0, report["topics"]["actuator_motors"]["nonfinite_samples"])
        self.assertTrue(report["topics"]["actuator_motors"]["motor_activity_exhaustive"])

    def test_nonfinite_motor_samples_are_typed_observations(self) -> None:
        """Count NaN and Inf samples without converting them to structural errors."""
        extra = message("D", struct.pack("<HQ2f", 3, 13, float("nan"), 0.0))
        extra += message("D", struct.pack("<HQ2f", 3, 14, float("inf"), 0.0))
        report = MODULE.scan_ulog(io.BytesIO(fixture(extra)))
        motors = report["topics"]["actuator_motors"]
        self.assertEqual("PASS", report["structural_status"])
        self.assertEqual(2, motors["nonfinite_samples"])
        self.assertEqual(1, motors["nonzero_samples"])
        self.assertFalse(motors["motor_activity_exhaustive"])

    def test_mixed_nonfinite_and_finite_nonzero_motor_sample(self) -> None:
        """Preserve finite activity when the same array also contains NaN."""
        extra = message("D", struct.pack("<HQ2f", 3, 13, float("nan"), -0.25))
        report = MODULE.scan_ulog(io.BytesIO(fixture(extra)))
        motors = report["topics"]["actuator_motors"]
        self.assertEqual("PASS", report["structural_status"])
        self.assertEqual(2, motors["nonzero_samples"])
        self.assertEqual(1, motors["nonfinite_samples"])

    def test_finite_zero_motor_sample_does_not_add_activity(self) -> None:
        """Keep the activity count unchanged for a finite all-zero array."""
        extra = message("D", struct.pack("<HQ2f", 3, 13, 0.0, -0.0))
        report = MODULE.scan_ulog(io.BytesIO(fixture(extra)))
        motors = report["topics"]["actuator_motors"]
        self.assertEqual(1, motors["nonzero_samples"])
        self.assertEqual(0, motors["nonfinite_samples"])
        self.assertTrue(motors["motor_activity_exhaustive"])

    def test_nonseekable_exact_budget_does_not_overread(self) -> None:
        """Fail at an exact budget boundary without consuming the next byte."""
        raw = fixture()
        stream = NonSeekableBytes(raw + b"sentinel")
        report = MODULE.scan_ulog(stream, max_bytes=len(raw))
        self.assertEqual("FAIL", report["structural_status"])
        self.assertEqual(len(raw), stream.position)

    def test_extended_flags_payload_is_compatible(self) -> None:
        """Accept and ignore compatible bytes after the defined B prefix."""
        header = fixture()[:16]
        raw = header + message("B", bytes(40) + b"compatible-tail")
        self.assertEqual("PASS", MODULE.scan_ulog(io.BytesIO(raw))["structural_status"])

    def test_invalid_header(self) -> None:
        """Reject invalid magic and version bytes."""
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(b"bad"))["structural_status"])
        raw = bytearray(fixture()); raw[7] = 2
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(raw))["structural_status"])

    def test_unknown_incompatibility(self) -> None:
        """Reject unknown B incompatibility flags."""
        raw = fixture(); start = 16 + 3
        altered = raw[:start + 8] + b"\x80" + raw[start + 9:]
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(altered))["structural_status"])

    def test_appended_offsets(self) -> None:
        """Require a packed nonempty offset prefix when DATA_APPENDED is set."""
        header = fixture()[:16]
        flags = bytearray(40)
        flags[8] = 1
        empty = header + message("B", bytes(flags))
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(empty))["structural_status"])
        struct.pack_into("<3Q", flags, 16, 16, 0, 17)
        sparse = header + message("B", bytes(flags))
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(sparse))["structural_status"])
        struct.pack_into("<3Q", flags, 16, 16, 0, 0)
        packed = header + message("B", bytes(flags))
        self.assertEqual("PASS", MODULE.scan_ulog(io.BytesIO(packed))["structural_status"])

    def test_flags_first_and_length(self) -> None:
        """Require one full B record in the first position."""
        header = fixture()[:16]
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(header + message("B", b"x")))["structural_status"])
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(header + message("F", b"x:y;")))["structural_status"])

    def test_malformed_and_cyclic_formats(self) -> None:
        """Reject malformed formats and recursive layouts when subscribed."""
        header = fixture()[:16] + message("B", bytes(40))
        bad = header + message("F", b"x:uint64_t;")
        cycle = header + message("F", b"x:x child;") + message("A", struct.pack("<BH", 0, 1) + b"x")
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(bad))["structural_status"])
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(cycle))["structural_status"])

    def test_duplicate_subscription_and_stale_data(self) -> None:
        """Reject reused active IDs and data after unsubscribe."""
        duplicate = message("A", struct.pack("<BH", 0, 1) + b"vehicle_local_position")
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(fixture(duplicate)))["structural_status"])
        stale = message("R", struct.pack("<H", 1)) + message("D", struct.pack("<HQf", 1, 20, 0.0))
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(fixture(stale)))["structural_status"])
        reused = message("R", struct.pack("<H", 1)) + duplicate
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(fixture(reused)))["structural_status"])

    def test_data_length_and_reversal(self) -> None:
        """Reject mismatched sample sizes and per-subscription time reversal."""
        short = message("D", struct.pack("<HQ", 1, 20))
        reverse = message("D", struct.pack("<HQf", 1, 1, 0.0))
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(fixture(short)))["structural_status"])
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(fixture(reverse)))["structural_status"])

    def test_truncation_and_limits(self) -> None:
        """Reject truncated records and both configured resource limits."""
        raw = fixture()
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(raw[:-1]))["structural_status"])
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(raw), max_bytes=len(raw) - 1)["structural_status"])
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(raw), max_messages=2)["structural_status"])

    def test_specialized_layout_mismatch(self) -> None:
        """Fail rather than guess when a specialized topic has the wrong type."""
        header = fixture()[:16] + message("B", bytes(40))
        raw = header + message("F", b"actuator_armed:uint64_t timestamp;uint8_t armed;")
        raw += message("A", struct.pack("<BH", 0, 7) + b"actuator_armed")
        raw += message("D", struct.pack("<HQB", 7, 1, 1))
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(raw))["structural_status"])

    def test_numbered_final_padding_may_be_omitted(self) -> None:
        """Accept omission of any valid numbered final padding field."""
        header = fixture()[:16] + message("B", bytes(40))
        raw = header + message("F", b"sample:uint64_t timestamp;uint8_t[4] _padding1;")
        raw += message("A", struct.pack("<BH", 0, 9) + b"sample")
        raw += message("D", struct.pack("<HQ", 9, 123))
        self.assertEqual("PASS", MODULE.scan_ulog(io.BytesIO(raw))["structural_status"])

    def test_internal_uint8_padding_preserves_following_offset(self) -> None:
        """Count internal uint8_t padding before a typed timestamp."""
        raw = padding_fixture(
            [("sample", "uint8_t value;uint8_t[3] _padding0;uint64_t timestamp;")],
            "sample", struct.pack("<B3xQ", 7, 123))
        report = MODULE.scan_ulog(io.BytesIO(raw))
        self.assertEqual("PASS", report["structural_status"])
        self.assertEqual(123, report["topics"]["sample"]["start_us"])

    def test_internal_char_padding_and_multiple_padding_fields(self) -> None:
        """Count multiple supported internal padding declarations."""
        raw = padding_fixture(
            [("sample", "char[2] _padding1;uint8_t value;uint8_t[3] _padding2;uint64_t timestamp;")],
            "sample", struct.pack("<2xB3xQ", 7, 456))
        self.assertEqual("PASS", MODULE.scan_ulog(io.BytesIO(raw))["structural_status"])

    def test_missing_internal_padding_fails(self) -> None:
        """Reject data shortened by an internal padding field."""
        raw = padding_fixture(
            [("sample", "uint64_t timestamp;uint8_t[4] _padding1;uint32_t value;")],
            "sample", struct.pack("<QI", 123, 7))
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(raw))["structural_status"])

    def test_nested_padding_preserves_parent_following_offset(self) -> None:
        """Include nested final padding when locating a parent timestamp."""
        raw = padding_fixture(
            [("child", "uint8_t value;uint8_t[3] _padding0;"),
             ("sample", "child nested;uint64_t timestamp;")],
            "sample", struct.pack("<B3xQ", 7, 789))
        report = MODULE.scan_ulog(io.BytesIO(raw))
        self.assertEqual("PASS", report["structural_status"])
        self.assertEqual(789, report["topics"]["sample"]["start_us"])

    def test_nested_final_padding_cannot_be_omitted(self) -> None:
        """Reject omission of nested padding that is internal to its parent."""
        raw = padding_fixture(
            [("child", "uint64_t timestamp;uint8_t[4] _padding0;"),
             ("sample", "child nested;uint32_t value;")],
            "sample", struct.pack("<QI", 123, 7))
        self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(raw))["structural_status"])

    def test_unsupported_padding_declarations_fail(self) -> None:
        """Reject missing, nonnumeric, pseudo, and non-byte padding forms."""
        schemas = ("uint8_t _padding;uint64_t timestamp;",
                   "uint8_t _paddingx;uint64_t timestamp;",
                   "uint8_t _padding1x;uint64_t timestamp;",
                   "uint16_t _padding1;uint64_t timestamp;")
        for schema in schemas:
            with self.subTest(schema=schema):
                raw = padding_fixture([("sample", schema)], "sample", struct.pack("<Q", 1))
                self.assertEqual("FAIL", MODULE.scan_ulog(io.BytesIO(raw))["structural_status"])


if __name__ == "__main__":
    unittest.main()
