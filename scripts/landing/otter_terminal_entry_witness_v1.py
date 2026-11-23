#!/usr/bin/env python3
"""Build the deterministic Otter terminal-entry witness from archived traces."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


SOURCE_COMMIT = "603771624be8290f53189d89c623e5aedb8c8858"
METHOD = "u020_descent_decoupled"
SAMPLE_DT = 0.01
CASES = (
    ("w64001-i62000-d090", "vessel_motion_w64001_dir090", "5b74b4d2110475d4a615f7228585f431467a0c7e5517f47ac7051441036387b4"),
    ("w64000-i62000-d090", "vessel_motion_w64000_dir090", "e7bcc156b5d4e2f0f9b3e466d91c3f7f951c5ce4100f76338dad9233791da551"),
    ("w64001-i62000-d045", "vessel_motion_w64001_dir045", "7178cd26f7919239029657c04a9f7ef14d1abf6c32eb7c9009681c10a103cd3e"),
)
BASE = Path("benchmarks/landing_v2/vessel_motion_source_v1/recorded/formal/formal")


def _scalar(sample, field):
    """Return the sole archived environment value for a sample field."""
    value = sample[field]
    if not isinstance(value, list) or len(value) != 1:
        raise ValueError(f"Invalid scalar field {field}")
    return value[0]


def _load_trace(root, relative, expected_hash):
    """Hash, decompress, and validate one contiguous archived sample stream."""
    raw = (root / relative).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_hash:
        raise ValueError(f"Archived trace hash changed: {relative}")
    records = [json.loads(line) for line in gzip.decompress(raw).splitlines() if line]
    samples = [sample for record in records for sample in record["physics"]]
    ids = [sample["sample_id"] for sample in samples]
    if not ids or any(type(value) is not int for value in ids):
        raise ValueError("Trace has no valid integer sample IDs")
    if ids != list(range(ids[0], ids[0] + len(ids))):
        raise ValueError("Trace sample IDs are not contiguous")
    return samples


def _time(index):
    """Convert a flattened zero-based index to solved episode time."""
    return None if index is None else (index + 1) * SAMPLE_DT


def _first(samples, predicate):
    """Return the first flattened index satisfying an observable predicate."""
    return next((index for index, sample in enumerate(samples) if predicate(sample)), None)


def _runs(indexed, field):
    """Return maximal true runs with inclusive endpoints and source IDs."""
    output = []
    start = None
    for position in range(len(indexed) + 1):
        active = position < len(indexed) and bool(_scalar(indexed[position][1], field))
        if active and start is None:
            start = position
        if not active and start is not None:
            first_index, first = indexed[start]
            last_index, last = indexed[position - 1]
            output.append({
                "start_s": _time(first_index), "end_s": _time(last_index),
                "sample_count": position - start,
                "first_sample_id": first["sample_id"], "last_sample_id": last["sample_id"],
            })
            start = None
    return output


def _reset_evidence(indexed, field, reason_fields):
    """Record observed true-to-false dwell resets without inferring dynamics."""
    resets = []
    for previous, current in zip(indexed, indexed[1:]):
        if _scalar(previous[1], field) and not _scalar(current[1], field):
            row = current[1]
            reasons = {name: bool(_scalar(row, name)) for name in reason_fields}
            resets.append({"time_s": _time(current[0]), "sample_id": row["sample_id"],
                           "observed": reasons, "dynamic_cause": "unknown"})
    return resets


def _reconstruct_recoveries(samples):
    """Reconstruct supervisor recovery edges from qualified, valid, and authority fields."""
    support_run = loss_run = 0
    support_seen = False
    events = []
    for index, row in enumerate(samples):
        valid = bool(_scalar(row, "load_valid"))
        contact = valid and bool(_scalar(row, "qualified_support"))
        flying = bool(_scalar(row, "actual_authority")) and not bool(_scalar(row, "aborted"))
        if flying and contact:
            support_run += 1
        elif flying:
            support_run = 0
        if flying and support_seen and valid and not contact:
            loss_run += 1
        else:
            loss_run = 0
        if flying and support_run >= 4:
            support_seen = True
        if flying and support_seen and loss_run >= 6:
            events.append({"time_s": _time(index), "sample_id": row["sample_id"]})
            support_seen = False
            loss_run = 0
    return events


def _case(root, scenario_id, scene, digest):
    """Derive one case witness solely from its hash-pinned raw trace."""
    relative = BASE / scene / "62000" / METHOD / "trace.jsonl.gz"
    samples = _load_trace(root, relative, digest)
    predicates = {
        "touch": lambda s: _scalar(s, "contact"),
        "support_confirmed": lambda s: _scalar(s, "true_support_s") >= .12 - 1e-9,
        "supervisor_lock": lambda s: not _scalar(s, "next_authority") and not _scalar(s, "aborted"),
        "unload_start": lambda s: _scalar(s, "applied_terminal"),
        "unload_complete": lambda s: _scalar(s, "actual_unload_s") >= .40 - 1e-9 and _scalar(s, "scale") <= 1e-7,
        "hold_start": lambda s: _scalar(s, "zero_output_retention_s") > 0,
        "hold_complete": lambda s: _scalar(s, "zero_output_retention_s") >= 1 - 1e-9,
    }
    indices = {name: _first(samples, predicate) for name, predicate in predicates.items()}
    events = {name: _time(index) for name, index in indices.items()}
    if any(indices[name] is None for name in predicates if name != "hold_complete"):
        raise ValueError(f"Missing terminal event in {scenario_id}")
    window = list(enumerate(samples))[indices["touch"]:indices["support_confirmed"]]
    counts = {field: sum(bool(_scalar(row, field)) for _, row in window)
              for field in ("contact", "safe", "qualified_support", "load_valid")}
    losses = sum(_scalar(a[1], "contact") and not _scalar(b[1], "contact")
                 for a, b in zip(window, window[1:]))
    hold = float(_scalar(samples[-1], "zero_output_retention_s"))
    recovery = {
        "scope": "A recovery requires 40 ms qualified support followed by a debounced 60 ms qualified loss while flying.",
        "raw_contact_loss_edges_before_truth_support": losses,
        "support_seen_is_not_raw_touch": True,
        "recorded_final_count": _scalar(samples[-1], "recoveries"),
        "reconstructed_edges": _reconstruct_recoveries(samples),
    }
    return {
        "scenario_id": scenario_id, "method": METHOD, "trace_path": relative.as_posix(),
        "trace_sha256": digest, "events_s": events, "hold_accumulated_s": hold,
        "hold_deficit_s": max(0.0, 1.0 - hold),
        "uninterrupted_hold_margin_at_start_s": 10.0 - (events["hold_start"] - SAMPLE_DT + 1.0),
        "recoveries_recorded": _scalar(samples[-1], "recoveries"),
        "pre_support_window": {
            "start_s": events["touch"], "end_s": events["support_confirmed"], "samples": len(window),
            "contact_samples": counts["contact"], "safe_samples": counts["safe"],
            "estimated_qualified_samples": counts["qualified_support"],
            "load_valid_samples": counts["load_valid"], "contact_loss_count": losses,
            "intervals": {field: _runs(window, field)
                          for field in ("contact", "safe", "qualified_support")},
        },
        "dwell_reset_evidence": {
            "truth_safe": _reset_evidence(window, "safe", ("contact", "safe")),
            "estimated_qualified": _reset_evidence(window, "qualified_support",
                                                    ("estimated_contact", "qualified_support", "load_valid")),
            "interpretation": "Truth-safe and estimated-qualified resets are separate observations; neither establishes an unmeasured physical cause.",
        },
        "recovery_scope": recovery,
    }


def build_witness(repository_root: Path) -> dict:
    """Return the read-only three-case archived witness for repository_root."""
    root = Path(repository_root)
    return {"schema_version": 1, "evidence": "ARCHIVED_ISAAC_SURROGATE_ONLY",
            "source_commit": SOURCE_COMMIT, "policy_inference": 0, "physics_samples": 0,
            "cases": [_case(root, *case) for case in CASES]}


def _write_json(path, value):
    """Write deterministic finite JSON with one trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    """Build and save the declared summary from an explicit repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path,
                        default=Path("benchmarks/landing_v2/otter_terminal_entry_witness_v1/summary.json"))
    args = parser.parse_args(argv)
    output = args.output if args.output.is_absolute() else args.repository_root / args.output
    _write_json(output, build_witness(args.repository_root))


if __name__ == "__main__":
    main()
