#!/usr/bin/env python3
"""Bounded, read-only parser for retrospective PX4 ULog v1 evidence."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import stat
import struct
from typing import BinaryIO


HEADER_MAGIC = b"ULog\x01\x12\x35"
PRIMITIVES = {
    "int8_t": (1, "b"), "uint8_t": (1, "B"), "bool": (1, "?"),
    "int16_t": (2, "h"), "uint16_t": (2, "H"),
    "int32_t": (4, "i"), "uint32_t": (4, "I"),
    "int64_t": (8, "q"), "uint64_t": (8, "Q"),
    "float": (4, "f"), "double": (8, "d"), "char": (1, "c"),
}


class ULogError(ValueError):
    """Represent a fail-closed ULog structure or resource-limit error."""


def _base_report() -> dict:
    """Return the invariant, non-qualifying report skeleton."""
    return {"file_format": "ULOG_V1", "structural_status": "FAIL",
            "qualification": "NOT_QUALIFIED", "final_method": "NOT_COMPLETE",
            "topics": {}, "record_count": 0, "errors": []}


def _read_exact(stream: BinaryIO, size: int, used: list[int], limit: int) -> bytes:
    """Read exactly size bytes while enforcing the total byte limit."""
    if size < 0 or used[0] + size > limit:
        raise ULogError("max_bytes exceeded")
    data = stream.read(size)
    if not isinstance(data, bytes) or len(data) != size:
        raise ULogError("truncated input")
    used[0] += size
    return data


def _parse_format(payload: bytes) -> tuple[str, list[tuple[str, str, int]]]:
    """Parse one ASCII F declaration into its name and ordered fields."""
    try:
        text = payload.decode("ascii")
        name, body = text.split(":", 1)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ULogError("malformed format declaration") from exc
    if not name or not name.replace("_", "a").isalnum() or not body.endswith(";"):
        raise ULogError("malformed format declaration")
    fields = []
    for item in body[:-1].split(";"):
        parts = item.strip().split()
        if len(parts) != 2:
            raise ULogError("malformed format field")
        type_name, field_name = parts
        count = 1
        if "[" in type_name:
            if not type_name.endswith("]") or type_name.count("[") != 1:
                raise ULogError("malformed array type")
            type_name, raw_count = type_name[:-1].split("[")
            if not raw_count.isdigit() or int(raw_count) < 1:
                raise ULogError("invalid array length")
            count = int(raw_count)
        if (not field_name or not field_name.replace("_", "a").isalnum()
                or any(existing[1] == field_name for existing in fields)):
            raise ULogError("invalid or duplicate field name")
        fields.append((type_name, field_name, count))
    return name, fields


def _layout(name: str, formats: dict, visiting: set[str]) -> tuple[int, dict]:
    """Resolve an unaligned format, including strictly declared padding bytes.

    Args:
        name: Format name to resolve.
        formats: Parsed format declarations keyed by name.
        visiting: Names in the current recursion path for cycle detection.
    Returns:
        The packed byte size and field offsets for the format.

    Padding participates in all offsets. Only the D-record length check may
    omit a top-level final padding field; nested padding remains part of its
    enclosing field's packed size.
    """
    if name in visiting:
        raise ULogError("cyclic format declaration")
    if name not in formats:
        raise ULogError("unresolved nested format")
    visiting.add(name)
    offset = 0
    result = {}
    fields = formats[name]
    for type_name, field_name, count in fields:
        if field_name.startswith("_padding"):
            suffix = field_name[len("_padding"):]
            if not suffix.isdigit() or type_name not in ("uint8_t", "char"):
                raise ULogError("unsupported padding field")
        if type_name in PRIMITIVES:
            unit, code = PRIMITIVES[type_name]
            result[field_name] = (offset, type_name, count, code)
        else:
            unit, _ = _layout(type_name, formats, visiting)
            result[field_name] = (offset, type_name, count, None)
        offset += unit * count
    visiting.remove(name)
    return offset, result


def _typed_metric(topic: str, layout: dict, data: bytes) -> dict[str, int | bool] | None:
    """Decode authorized typed metrics without treating values as structure."""
    if topic == "actuator_armed":
        field = layout.get("armed")
        if field is None or field[1:3] != ("bool", 1):
            raise ULogError("unverifiable actuator_armed.armed layout")
        return {"armed_true_samples": int(bool(data[field[0]]))}
    if topic == "actuator_motors":
        field = layout.get("control")
        if field is None or field[1] != "float" or field[2] < 1:
            raise ULogError("unverifiable actuator_motors.control layout")
        values = struct.unpack_from("<" + str(field[2]) + "f", data, field[0])
        finite = [value for value in values if math.isfinite(value)]
        nonfinite = len(finite) != len(values)
        return {"nonzero_samples": int(any(value != 0.0 for value in finite)),
                "nonfinite_samples": int(nonfinite),
                "motor_activity_exhaustive": not nonfinite}
    return None


def scan_ulog(stream: BinaryIO, *, max_bytes: int = 33554432,
              max_messages: int = 1000000) -> dict:
    """Scan a ULog v1 stream and return bounded structural observations.

    Args:
        stream: Binary readable stream positioned at the ULog header.
        max_bytes: Maximum bytes consumed, including the header.
        max_messages: Maximum framed messages accepted.
    Returns:
        A report that never promotes the input to qualified flight evidence.
    """
    report = _base_report()
    used = [0]
    try:
        if max_bytes < 16 or max_messages < 1:
            raise ULogError("invalid resource limit")
        header = _read_exact(stream, 16, used, max_bytes)
        if header[:7] != HEADER_MAGIC or header[7] != 1:
            raise ULogError("invalid ULog magic or unsupported version")
        formats: dict[str, list] = {}
        subscriptions: dict[int, dict] = {}
        seen_ids: set[int] = set()
        saw_flags = False
        appended_offsets = (0, 0, 0)
        while True:
            # Do not probe for EOF when the byte budget is exhausted: a
            # nonseekable source must never lose the first out-of-budget byte.
            if used[0] >= max_bytes:
                raise ULogError("max_bytes exceeded")
            first = stream.read(1)
            if first == b"":
                break
            if not isinstance(first, bytes):
                raise ULogError("binary stream required")
            used[0] += 1
            if used[0] > max_bytes:
                raise ULogError("max_bytes exceeded")
            rest = _read_exact(stream, 2, used, max_bytes)
            size, kind_value = struct.unpack("<HB", first + rest)
            if report["record_count"] >= max_messages:
                raise ULogError("max_messages exceeded")
            report["record_count"] += 1
            payload = _read_exact(stream, size, used, max_bytes)
            kind = chr(kind_value)
            if report["record_count"] == 1 and kind != "B":
                raise ULogError("B must be the first message")
            if kind == "B":
                if saw_flags or len(payload) < 40:
                    raise ULogError("invalid B message")
                saw_flags = True
                incompat = int.from_bytes(payload[8:16], "little")
                if incompat & ~1:
                    raise ULogError("unknown incompatibility flag")
                appended_offsets = struct.unpack_from("<3Q", payload, 16)
                nonzero_offsets = [value for value in appended_offsets if value]
                if incompat & 1:
                    # Appended sections form a packed prefix; a zero terminates
                    # the list, so later nonzero offsets would be ambiguous.
                    first_zero = next((index for index, value in enumerate(appended_offsets)
                                       if value == 0), len(appended_offsets))
                    if (not nonzero_offsets
                            or any(appended_offsets[first_zero:])
                            or any(value < 16 for value in nonzero_offsets)
                            or nonzero_offsets != sorted(nonzero_offsets)):
                        raise ULogError("invalid appended-data offset")
                if not incompat & 1 and any(appended_offsets):
                    raise ULogError("appended offsets without flag")
            elif kind == "F":
                name, fields = _parse_format(payload)
                if name in formats:
                    raise ULogError("duplicate format declaration")
                formats[name] = fields
            elif kind == "A":
                if len(payload) < 4:
                    raise ULogError("malformed subscription")
                multi_id, msg_id = struct.unpack_from("<BH", payload)
                try:
                    name = payload[3:].decode("ascii")
                except UnicodeDecodeError as exc:
                    raise ULogError("non-ASCII subscription") from exc
                if msg_id in seen_ids or name not in formats or multi_id > 255:
                    raise ULogError("duplicate or unresolved subscription")
                expected, layout = _layout(name, formats, set())
                seen_ids.add(msg_id)
                subscriptions[msg_id] = {"name": name, "size": expected,
                                         "layout": layout, "last": None}
                topic_report = report["topics"].setdefault(
                    name, {"samples": 0, "start_us": None, "end_us": None,
                           "timestamp_reversals": 0})
                if name == "actuator_motors":
                    topic_report.setdefault("nonzero_samples", 0)
                    topic_report.setdefault("nonfinite_samples", 0)
                    topic_report.setdefault("motor_activity_exhaustive", True)
            elif kind == "R":
                if len(payload) != 2:
                    raise ULogError("malformed unsubscribe")
                msg_id = struct.unpack("<H", payload)[0]
                if msg_id not in subscriptions:
                    raise ULogError("unknown unsubscribe ID")
                del subscriptions[msg_id]
            elif kind == "D":
                if len(payload) < 2:
                    raise ULogError("malformed data message")
                msg_id = struct.unpack_from("<H", payload)[0]
                if msg_id not in subscriptions:
                    raise ULogError("unknown or stale data ID")
                sub = subscriptions[msg_id]
                data = payload[2:]
                # Only final padding bytes may be absent from D records.
                required = sub["size"]
                final_name = next(reversed(sub["layout"]), None)
                padding = (sub["layout"].get(final_name)
                           if final_name and final_name.startswith("_padding") else None)
                minimum = padding[0] if padding and padding[0] + padding[2] == required else required
                if not minimum <= len(data) <= required:
                    raise ULogError("data length does not match format")
                timestamp = sub["layout"].get("timestamp")
                if timestamp is None or timestamp[1:3] != ("uint64_t", 1) or len(data) < timestamp[0] + 8:
                    raise ULogError("missing typed uint64 timestamp")
                stamp = struct.unpack_from("<Q", data, timestamp[0])[0]
                topic = report["topics"][sub["name"]]
                if sub["last"] is not None and stamp < sub["last"]:
                    topic["timestamp_reversals"] += 1
                    raise ULogError("timestamp reversal")
                sub["last"] = stamp
                topic["samples"] += 1
                topic["start_us"] = stamp if topic["start_us"] is None else min(topic["start_us"], stamp)
                topic["end_us"] = stamp if topic["end_us"] is None else max(topic["end_us"], stamp)
                metric = _typed_metric(sub["name"], sub["layout"], data)
                if metric:
                    for key, observed in metric.items():
                        if key == "motor_activity_exhaustive":
                            topic[key] = topic.get(key, True) and observed
                        else:
                            topic[key] = topic.get(key, 0) + int(observed)
            # Unknown message kinds are forward-compatible only at framing level.
        if not saw_flags:
            raise ULogError("missing B message")
        # Validate unused declarations too: malformed type graphs cannot be
        # considered structurally sound merely because no A record used them.
        for name in formats:
            _layout(name, formats, set())
        if any(offset > used[0] for offset in appended_offsets):
            raise ULogError("appended-data offset exceeds input")
        report["structural_status"] = "PASS"
    except (ULogError, OSError, struct.error, OverflowError) as exc:
        report["errors"].append(str(exc))
    return report


def _open_input(path: Path, max_bytes: int) -> BinaryIO:
    """Open one regular non-symlink input and verify its stable bounded size."""
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise ULogError("input must be a regular non-symlink file")
    if before.st_size > max_bytes:
        raise ULogError("input exceeds max_bytes")
    stream = path.open("rb")
    after = os.fstat(stream.fileno())
    if (after.st_dev, after.st_ino, after.st_size) != (before.st_dev, before.st_ino, before.st_size):
        stream.close()
        raise ULogError("input changed while opening")
    return stream


def main(argv: list[str] | None = None) -> int:
    """Run the read-only CLI and print a deterministic JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        with _open_input(args.input, 33554432) as stream:
            report = scan_ulog(stream)
    except (OSError, ULogError) as exc:
        report = _base_report()
        report["errors"].append(str(exc))
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return 0 if report["structural_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
