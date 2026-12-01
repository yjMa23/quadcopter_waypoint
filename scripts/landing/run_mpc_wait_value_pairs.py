#!/usr/bin/env python3
"""Owner-gated runner for the four frozen M1 MPC COMMIT/WAIT pairs."""

from __future__ import annotations

import argparse
import json
import hashlib
import math
from pathlib import Path
import re
import subprocess

SCENARIOS = tuple(f"w{w}-i{i}-d090" for w in (64200, 64201) for i in (62200, 62201))
VIDEO = {"resolution": [1280, 720], "codec": "H.264", "pixel_format": "yuv420p",
         "fps": 20, "frame_period_s": 0.05, "faststart": True,
         "include_all_outcomes": True, "preserve_raw_and_manifest": True,
         "terminal_held_frame_counts_toward_dwell": False}
PINNED = {"acados_version": "0.4.0",
          "acados_commit": "43354449192aa51557abda37d1bc17d907077354",
          "casadi_version": "3.6.7"}


def experiment_contract() -> dict:
    """Return the frozen causal paired design without starting Isaac or MPC."""
    return {"scenarios": SCENARIOS, "branches": {"A": "FIRST_JOINTLY_LEGAL_COMMIT",
            "B": "WAIT_ONCE_THEN_FROZEN_ROLLING_RULE"}, "deadline_s": 10.0,
            "deadline_basis": "reset_epoch", "physics_dt_s": 0.01, "wait_period_s": 0.05,
            "shared_reset_and_deterministic_prefix": True,
            "prefix_includes": ["hidden_state", "causal_observation", "noise"],
            "noise_index": "absolute_time", "legality_if_unobservable": None,
            "dwell_s": {"mpc": 0.1, "support": 0.12, "unload": 0.4,
                        "isaac": 1.0, "primary": 1.0}, "video": VIDEO,
            "training_updates": 0}


def check_prefix(a, b):
    """Require exact cumulative fingerprints at the same externally observed decision tick."""
    if (a != b or type(a.get("tick")) is not int or a["tick"] not in range(0, 1000, 5)
            or not re.fullmatch("[0-9a-f]{64}", a.get("sha256", ""))):
        raise ValueError("paired prefix mismatch before first divergent decision")


def prefix_blocker(a, b):
    """Require two equal live prefix receipts before either branch may choose a distinct action."""
    if a is None or b is None:
        return "MISSING_BOTH_LIVE_RESET_PREFIXES"
    try:
        check_prefix(a, b)
    except ValueError:
        return "DIVERGENT_LIVE_RESET_PREFIXES"
    return None


def assess_pairs(coupling_run, admission_binary=None, wait_qualification=None):
    """Authenticate one observed run and evaluate the frozen native window/owner gates per solve."""
    run = Path(coupling_run)
    registration = (run.parent/"registration.json").read_bytes()
    started = json.loads((run/"started.json").read_bytes())["registration"]
    owner_exit = json.loads((run.parent/"owner_exit.json").read_bytes())
    if (started != json.loads(registration) or owner_exit["returncode"] != 0 or
            owner_exit["registration_sha256"] != hashlib.sha256(registration).hexdigest()):
        raise ValueError("engineering registration does not match independent owner exit")
    periods = {"OTTER089_NUMERICAL_COUPLING_ONLY": 1,
               "OTTER089_TWO_PERIOD_NUMERICAL_FEEDBACK_ONLY": 2}.get(started["scope"])
    if periods is None or started["scenario"] != SCENARIOS[0]:
        raise ValueError("unknown engineering fixture")
    if admission_binary is None:
        admission_binary = Path(started["solver"]).with_name("isaac_science_admission")
    names = ["started.json","ticks.jsonl","native_solves.jsonl","solve.json"]
    if periods == 2:
        names.append("solve-2.json")
    raw = {name:(run/name).read_bytes() for name in names}
    hashes = {name:hashlib.sha256(data).hexdigest() for name,data in raw.items()}
    rows = [json.loads(line) for line in raw["ticks.jsonl"].splitlines()]
    native = [json.loads(line) for line in raw["native_solves.jsonl"].splitlines()]
    cap = 3+5*periods
    if (len(rows) != 1+5*periods or len(native) != cap*2 or
            started["budget"]["native_solves"] != cap or started["budget"]["solver_calls"] != periods):
        raise ValueError("wrong engineering budget or number of native receipts")
    for i,r in enumerate(native):
        if (r["event"] != ("reserve" if i%2 == 0 else "complete") or r["reserved"] != i//2+1
                or r["completed"] != (i+1)//2 or r["limit"] != cap or not math.isclose(r["dt"], .01, abs_tol=1e-8)):
            raise ValueError("native engineering receipts are incomplete")
    probes, commands = [], []
    for idx in range(periods):
        name = "solve.json" if idx == 0 else "solve-2.json"
        record = json.loads(raw[name])
        result, tick = record["result"], 1+5*idx
        if (result["protocol"] != "ISAAC089_NUMERICAL_V1" or result["solver_called"] is not True
                or result["raw_status"] != 0 or result["status"] != "VALIDATED_CANDIDATE" or result["tick"] != tick
                or record["observation"] != rows[tick-1]["observed"] or (idx and record["previous_control"] != commands[-1])):
            raise ValueError("numerical result does not match its causal packet or previously adopted input")
        commands.append(result["control"])
        evidence = subprocess.run([str(admission_binary)], input=json.dumps(dict(record, receipt_sha256=hashes[name])),
                                  text=True, capture_output=True, timeout=8, check=True)
        probe = json.loads(evidence.stdout)
        if probe["tick"] != tick or probe["receipt_sha256"] != hashes[name]:
            raise ValueError("eligibility evidence does not bind this received packet")
        probes.append(probe)
    for i, row in enumerate(rows,1):
        tick = row["record"]
        if (tick["tick"] != i or row["observed"]["tick"] != i or tick["time_s"] != i/100
                or tick["control_phase"] != ("ENGINEERING_HOVER_PRIME" if i == 1 else "NUMERICAL_NMPC")
                or (i > 1 and not math.isclose(tick["force_flu_n"][2], commands[(i-2)//5][0], abs_tol=1e-7))):
            raise ValueError("engineering tick timeline or applied thrust changed")
    blocked = set()
    for probe in probes:
        for key in ("runtime_window","observed_bounded_window"):
            if not probe[key]["constructed"]:
                blocked.add(f"{key}: {probe[key]['reason']}")
        if not probe["prediction"]["accepted"]:
            blocked.add(f"prediction guard: {probe['prediction']['reason']}")
        if not probe["ownership"]["terminal_output_eligible"]:
            blocked.add(f"ownership gate: {probe['ownership']['reason']}")
    if not any(row["record"]["qualified_first_contact"] is True for row in rows):
        blocked.add("no independently qualified first-foot contact in measured evidence")
    if wait_qualification is None:
        wait_qualification = run.parent.parent/"wait_forecast_qualification/receipt.json"
    wait_check = None
    if periods == 2 and Path(wait_qualification).is_file():
        proof = json.loads(Path(wait_qualification).read_bytes())
        archived = proof["archived_evidence_hashes"]
        if (proof["scope"] != "WAIT_CAUSAL_SOURCE_QUALIFICATION_ONLY" or
                any(hashlib.sha256((run/name).read_bytes()).hexdigest() != archived[name]
                    for name in ("ticks.jsonl", "reset_observation.json", "solve.json", "solve-2.json"))):
            raise ValueError("WAIT source evidence is not from these engineering intervals")
        wait_check = dict(status=proof["status"], wait_legal=proof["wait_legal"],
                          optimistic_ball_hold_check=proof["optimistic_ball_hold_check"],
                          qualification_sha256=hashlib.sha256(Path(wait_qualification).read_bytes()).hexdigest())
        if proof["wait_legal"] is not True:
            blocked.add("50 ms WAIT: "+proof["status"])
    # These engineering fixtures carry one owner and no A/B registration. Replaying
    # a scalar digest from this fixture as both branches would create fictitious twins.
    return dict(result="BLOCKED_BEFORE_ANY_BRANCH", admitted=False, scope=started["scope"],
                engineering_native_solves=cap, engineering_command_ticks=periods*5, blockers=sorted(blocked),
                coupling_input_sha256=hashes, admission_binary_sha256=hashlib.sha256(Path(admission_binary).read_bytes()).hexdigest(),
                window_probes=probes, wait_check=wait_check, pairs=[dict(scenario=scenario, prefix_status="NOT_REACHED_BEFORE_ADMISSION",
                commit_legal=None, wait_legal=None, branches_started=0, decision_time_s=None) for scenario in SCENARIOS],
                registration_scope=started["scope"], scientific_owner_registered=False,
                performance_denominator=0,new_physics_steps=0)


def main() -> int:
    """Describe the frozen design or attempt scientific admission using real engineering evidence."""
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--describe", action="store_true")
    action.add_argument("--run", metavar="COUPLING_RUN", type=Path)
    parser.add_argument("--admission-binary", type=Path, help="independently built isaac_science_admission executable")
    parser.add_argument("--wait-qualification", type=Path, help="optional independently measured WAIT proof receipt")
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(experiment_contract(), sort_keys=True))
        return 0
    try:
        report = assess_pairs(args.run, args.admission_binary, args.wait_qualification)
    except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.SubprocessError) as exc:
        report = dict(result="INVALID_ENGINEERING_EVIDENCE", admitted=False, reason=str(exc),
                      branches_started=0, new_physics_steps=0, performance_denominator=0)
    print(json.dumps(report, sort_keys=True))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
