"""Recheck the stopped anchor and report its contact provenance without simulation."""

import argparse
import gzip
import json
from pathlib import Path
import sys

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parents[2]
sys.path.insert(0, str(ROOT / "scripts/landing"))

from _cold_start_checks import check_sample  # noqa: E402
from cold_start_recovery_v1 import lines, save_json, sha256  # noqa: E402


def analyze(worker, tolerance):
    """Reconcile the complete 100 Hz prefix and independently locate the automatic-reset failure."""
    path = worker / "samples.jsonl.gz"
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    events = list(lines(worker / "events.jsonl"))
    physical = [event for event in events if event["event"] == "physical"]
    if [event["ordinal"] for event in physical] != list(range(1, 699)):
        raise ValueError("Unexpected number or ordering of independent native callbacks")
    stopped, prefix = rows[-1], rows[:-1]
    if ([row["episode_sample_id"] for row in prefix] != list(range(697))
            or [row["global_sample_id"] for row in prefix] != list(range(2, 699))
            or stopped["reset_kind"] != "automatic"):
        raise ValueError("Anchor evidence changed")
    numeric = {}
    for k, row in enumerate(prefix):
        previous = prefix[k - 1] if k else None
        source = prefix[max(0, k - 2)] if k else None
        for key, value in check_sample(row, previous, tolerance, source=source).items():
            numeric[key] = max(value, numeric.get(key, 0.))
    try:
        check_sample(stopped, prefix[-1], tolerance)
    except ValueError as error:
        recorded, = [row["error"] for row in events if row["event"] == "technical_error"]
        if repr(error) != recorded:
            raise ValueError("Rebuilt stop differs from the saved worker error") from error
    else:
        raise ValueError("Archived anchor stop was not detected")
    prior = prefix[-1]
    if (stopped["global_sample_id"] != prior["global_sample_id"]
            or stopped["global_time_s"] != prior["global_time_s"]
            or stopped["raw_contact_force_n"] != prior["raw_contact_force_n"]):
        raise ValueError("Reset and last-solve contact evidence differ")
    observed = {}
    predicates = {
        "touch": lambda row: row["contact"],
        "estimated_touch": lambda row: row["estimate"]["contact_estimate"],
        "support_confirmed": lambda row: row["evaluator"]["support_confirmed"],
        "supervisor_lock": lambda row: not row["applied_authority"] and not row["supervisor"]["aborted"],
        "first_zero_output": lambda row: row["applied_terminal"] and not any(row["force_b_n"] + row["torque_b_nm"]),
        "retention_success_latch": lambda row: row["evaluator"]["success"],
    }
    for key, predicate in predicates.items():
        index = next((row["episode_sample_id"] for row in prefix[1:] if predicate(row)), None)
        observed[key] = None if index is None else index / 100.
    before_after = ("global_sample_id", "global_time_s", "episode_sample_id", "episode_time_s",
                    "raw_contact_force_n", "truth", "estimate", "evaluator", "pending_packet_ids", "consumed")
    return dict(
        status="TECHNICAL_STOP_BEFORE_FINAL_PUBLIC_RETURN",
        slot=stopped["slot"], observed_episode_events_s=observed,
        checks=dict(solved_prefix_passed=len(prefix) - 1, max_residuals=numeric,
                    calls_invoked=sum(row["event"] == "invoke" for row in events),
                    calls_returned=sum(row["event"] == "return" for row in events),
                    native_solves=len(physical), error=recorded),
        last_solved={key: prior[key] for key in before_after},
        automatic_reset={key: stopped[key] for key in before_after},
        contact_data_at_reset="Last solved PhysX contact cache read after reset, with no new solve",
        source_sha256={name: sha256(worker / name) for name in ("events.jsonl", "samples.jsonl.gz")},
    )


def main():
    """Write the selected archived-anchor stop evidence as deterministic JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((BENCH / "manifest.json").read_text())
    save_json(args.output, analyze(BENCH / "recorded/anchors", manifest["tolerance"]))


if __name__ == "__main__":
    main()
