"""Reconcile the closed envelope-v1 journal with solved traces and write delivery artifacts."""

from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

from prepare import BENCH, ROOT, file_sha

RUN = ROOT / "evaluation"
LIMIT = 2.5
EPS = 1e-9
METRICS = (
    "first_contact_lateral_m", "first_contact_abs_normal_mps", "first_contact_tangent_mps",
    "first_contact_attitude_rad", "peak_contact_force_n", "qualified_support_interruptions",
    "world_radius_max_m", "reference_limited_fraction_all", "reference_limited_fraction_authority",
    "reference_speed_peak_mps", "reference_final_accel_peak_mps2",
)


def stats(values):
    """Return finite sample count, mean, linear P95 and observed maximum for optional scalars."""
    valid = [value for value in values if value is not None]
    if not valid:
        return dict(n=0, mean=None, p95=None, worst=None)
    if not np.isfinite(valid).all():
        raise ValueError("Nonfinite metric evidence")
    return dict(n=len(valid), mean=float(np.mean(valid)), p95=float(np.percentile(valid, 95)),
                worst=max(valid))


def journal():
    """Read append-only events, retaining an interrupted tail as missing evidence if needed."""
    attempts, cells, evidence = {}, {}, {}
    problems = []
    last_cell = None
    path = RUN / "events.jsonl"
    if path.exists():
        with path.open() as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith("\n"):
                        raise
                    problems.append("truncated journal tail")
                    break
                kind = event.pop("event")
                if kind == "cell_start":
                    last_cell = event
                elif kind == "cell_end":
                    cells[event["label"]] = event
                elif kind == "initial":
                    evidence.setdefault("initial", {})[event["label"]] = event
                elif kind in {"admit", "invoke", "return", "terminal"}:
                    key = (event["label"], event["seed"])
                    if kind == "admit":
                        if key in attempts or event["reserved"] != 250:
                            raise ValueError(f"Duplicate or invalid admission {key}")
                        attempts[key] = dict(invoked=0, returned=0, reserved=event["reserved"])
                        continue
                    a = attempts[key]
                    if kind == "invoke":
                        a["invoked"] += 1
                        if event["step"] != a["invoked"] or a["invoked"] != a["returned"] + 1:
                            raise ValueError(f"Policy invocation journal mismatch {key}")
                    elif kind == "return":
                        a["returned"] += 1
                        if event["step"] != a["returned"] or a["invoked"] != a["returned"]:
                            raise ValueError(f"Policy return journal mismatch {key}")
                    else:
                        if "terminal" in a or event["row"]["transitions"] != a["returned"]:
                            raise ValueError(f"Terminal journal mismatch {key}")
                        a["terminal"] = event["row"]
                else:
                    evidence[kind] = event
    return attempts, cells, evidence, last_cell, problems


def trace_steps(label, problems):
    """Yield recorded public policy steps from one existing cell gzip stream."""
    path = RUN / label / "trace.jsonl.gz"
    if path.exists():
        try:
            with gzip.open(path, "rt") as stream:
                for step, line in enumerate(stream):
                    row = json.loads(line)
                    if row["step"] != step or len(row["physics"]) != 4:
                        raise ValueError(f"Trace step or decimation mismatch {label}/{step}")
                    yield row
        except (EOFError, OSError, json.JSONDecodeError) as exc:
            problems.append(f"{label}: incomplete trace ({exc})")


def first_time(samples, condition):
    """Return the first matching solved sample time in local seconds, or None."""
    return next((i / 100 for i, sample in enumerate(samples, 1) if condition(sample)), None)


def failure_detail(row, diagnostics):
    """Classify only physical predicates or deadline mechanisms directly visible in the trace."""
    reason = row["reason"]
    if row["success"]:
        return None
    if reason == "fatal":
        fatal = row["first_fatal"] or {}
        kinds = []
        if fatal.get("world_radius_exceeded") or fatal.get("world_height_high"):
            kinds.append("world_boundary")
        if any(fatal.get(flag) for flag in ("missed_deck_footprint", "ground_slab_contact", "world_height_low")):
            kinds.append("miss_or_ground")
        if fatal.get("hard_deck_contact"):
            kinds.append("hard_deck_contact")
        return "+".join(kinds) or "unknown"
    if reason != "deadline":
        return {
            "contact_lost_during_unload": "support_lost_during_unload",
            "retention_failed": "unload_or_retention_failed",
            "premature_estimated_handover": "premature",
            "control_abort": "control_abort",
        }.get(reason, "unknown")
    if diagnostics["unload_start_s"] is not None:
        return "unload_or_retention_incomplete"
    if diagnostics["true_support_interrupted"]:
        return "true_support_lost_before_handover"
    contact = row["first_contact_s"] if row["first_contact_seen"] else None
    xy = diagnostics["xy_error_at_latest_contact_m"]
    z = diagnostics["height_at_latest_contact_m"]
    if (contact is None or contact > 8.48 + EPS) and xy is not None and xy < .12 and z > .025:
        return "late_descent"
    if (xy is not None and xy >= .12 and diagnostics["final_xy_error_m"] >= .12
            and not diagnostics["any_inside_target_last_1_52s"]):
        return "tracking_insufficient"
    if contact is not None and diagnostics["first_true_support_s"] is None:
        return "qualified_chain_never_reached_true_support"
    return "unknown"


def episode_metrics(row, steps):
    """Return one terminal row enriched by read-only 100 Hz trace metrics and timing evidence."""
    samples = [{key: value[0] if isinstance(value, list) else value for key, value in sample.items()}
               for step in steps for sample in step["physics"]]
    if len(samples) != row["transitions"] * 4 or not samples:
        raise ValueError(f"Trace length mismatch for completed seed {row['scenario_seed']}")
    first, *rest = samples
    for prev, curr in zip(samples, rest):
        if curr["sample_id"] != prev["sample_id"] + 1:
            raise ValueError("Solved sample IDs are discontinuous")
    contact = row["first_contact_seen"]
    flight = [s for s in samples if s["actual_authority"]]
    qualified = [s["qualified_support"] for s in samples]
    at_latest = samples[847] if len(samples) >= 848 else None
    # The frozen evaluator still owns success. Check the recorded physical chain independently.
    support = first_time(samples, lambda s: s["true_support_s"] >= .12 - EPS)
    unloaded = first_time(samples, lambda s: s["actual_unload_s"] >= .40 - EPS and s["scale"] <= 1e-7)
    retained = first_time(samples, lambda s: s["zero_output_retention_s"] >= 1. - EPS)
    # The evaluator stops its timer at success, possibly before the final sample of the public step.
    keeping = [s for i, s in enumerate(samples, 1) if s["zero_output_retention_s"] > 0.
               and (retained is None or i <= round(retained * 100))]
    zero_wrench_hold = all(s["safe"] and max(map(abs, s["applied_force_b_n"])) <= 1e-12
                           and max(map(abs, s["applied_torque_b_nm"])) <= 1e-12 for s in keeping)
    if row["success"] and not (support is not None and unloaded is not None and retained is not None
                               and support <= unloaded < retained and zero_wrench_hold and len(keeping) >= 100):
        raise ValueError(f"Unverified success chain for seed {row['scenario_seed']}")
    ids = [(sum(s["success_event"] for s in samples), row["success_event_count"]),
           (sum(s["failed_terminal_event"] for s in samples), row["failure_event_count"])]
    if any(actual != expected for actual, expected in ids):
        raise ValueError("Trace terminal event count mismatch")
    peak_world = max(s["world_radius_m"] for s in samples)
    all_ratio = sum(s["reference_limited"] for s in samples) / len(samples)
    if abs(all_ratio - row["saturation_fraction"]) > 1e-7:
        raise ValueError("Reference-limit evidence disagrees with old counters")
    duration = row["elapsed_s"] if row["success"] else 10.
    result = dict(
        reason=row["reason"], success=row["success"], actual_elapsed_s=row["elapsed_s"],
        completion_time_s=duration, completion_time_margin_s=10. - duration,
        return_=row["return_"], first_contact_s=row["first_contact_s"] if contact else None,
        first_contact_lateral_m=math.hypot(*row["first_contact_error_m"][:2]) if contact else None,
        first_contact_abs_normal_mps=abs(row["first_contact_velocity_mps"][2]) if contact else None,
        first_contact_tangent_mps=math.hypot(*row["first_contact_velocity_mps"][:2]) if contact else None,
        first_contact_attitude_rad=row["first_contact_angle_rad"] if contact else None,
        peak_contact_force_n=row["max_force_n"] if contact else None,
        qualified_support_interruptions=sum(a and not b for a, b in zip(qualified, qualified[1:])),
        support_final_s=row["support_s"], unload_final_s=row["unload_s"], retention_final_s=row["retention_s"],
        first_true_support_s=support, unload_start_s=first_time(samples, lambda s: s["actual_unload_s"] > 0.),
        unload_complete_s=unloaded, hold_complete_s=retained,
        zero_wrench_confirmed=zero_wrench_hold if keeping else None,
        true_support_interrupted=any(
            a["true_support_s"] >= .12 - EPS and b["true_support_s"] < EPS for a, b in zip(samples, rest)
        ),
        world_radius_initial_solved_m=first["world_radius_m"],
        world_radius_max_m=peak_world, world_margin_min_m=LIMIT - peak_world,
        reference_limited_fraction_all=all_ratio,
        reference_limited_fraction_authority=(sum(s["reference_limited"] for s in flight) / len(flight)
                                              if flight else None),
        reference_speed_peak_mps=max((math.hypot(*s["applied_reference"]) for s in flight), default=None),
        reference_final_accel_peak_mps2=max((math.hypot(*s["acceleration"]) for s in flight), default=None),
        xy_error_at_latest_contact_m=math.hypot(*at_latest["error"][:2]) if at_latest else None,
        height_at_latest_contact_m=at_latest["error"][2] if at_latest else None,
        final_xy_error_m=math.hypot(*samples[-1]["error"][:2]), final_height_m=samples[-1]["error"][2],
        any_inside_target_last_1_52s=any(math.hypot(*s["error"][:2]) < .12 for s in samples[847:]),
        control_abort=row["control_abort"], abort_reason=row["abort_reason"],
        success_event_count=row["success_event_count"], failure_event_count=row["failure_event_count"],
        first_fatal=row["first_fatal"],
    )
    result["failure_category"] = failure_detail(row, result)
    return result


def geometry_summary():
    """Reduce full per-seed geometry to aggregate extrema for the report plus retained raw evidence."""
    data = json.loads((ROOT / "geometry.json").read_text())
    summary = {}
    for profile, envelope in data.items():
        details = dict(scenario_count=len(envelope["seeds"]), point_order=envelope["point_order"],
                       sampled_min_xyz_m=np.min(envelope["sampled_min_xyz_m"], axis=0).tolist(),
                       sampled_max_xyz_m=np.max(envelope["sampled_max_xyz_m"], axis=0).tolist(),
                       sampled_horizontal_translation_max_mps=float(
                           np.linalg.norm(envelope["translation_velocity_xy_mps"], axis=1).max()))
        for field, values in envelope.items():
            if field.startswith(("sampled_", "analytical_")) and field not in details:
                reduce = min if "min" in field or "lower" in field else max
                details[field] = reduce(values) if field != "sampled_world_radius_max_m" else max(map(max, values))
        summary[profile] = details
    return summary


def summarize_cell(rows, cell_result):
    """Report cell status, all attempted outcomes and null-safe aggregate contact and timing metrics."""
    attempted = [row for row in rows if row["status"] != "NOT_RUN"]
    complete = [row for row in attempted if row["status"] == "COMPLETED"]
    successes = [row for row in complete if row["success"]]
    return dict(
        status=("NOT_RUN" if not attempted else "INCOMPLETE" if cell_result is None else
                "PASS" if cell_result["passed"] else "FAIL"),
        registered=len(rows), attempts=len(attempted), completed=len(complete), successes=len(successes),
        recorded_reasons=dict(Counter(row["reason"] for row in attempted)),
        failure_categories=dict(Counter(row["failure_category"] for row in attempted if not row.get("success"))),
        completion_time_s=stats(row["completion_time_s"] for row in attempted),
        completion_time_margin_min_s=min((row["completion_time_margin_s"] for row in attempted), default=None),
        successful_completion_time_margin_min_s=min((row["completion_time_margin_s"] for row in successes),
                                                    default=None),
        true_support_completed=sum(row["first_true_support_s"] is not None for row in complete),
        unload_completed=sum(row["unload_complete_s"] is not None for row in complete),
        hold_completed=sum(row["hold_complete_s"] is not None for row in complete),
        strict_zero_wrench_successes=sum(row["zero_wrench_confirmed"] is True for row in successes),
        world_margin_min_m=min((row["world_margin_min_m"] for row in complete), default=None),
        reset_history_nonzero=sum(row.get("reset_observed_body_angular_norm_rps", 0.) > 1e-6
                                  for row in complete),
        reset_history_matches_previous=sum(
            row.get("reset_angular_norm_matches_previous") is True for row in complete
        ),
        fatalities=sum(row.get("reason") == "fatal" for row in complete),
        premature=sum(row.get("reason") == "premature_estimated_handover" for row in complete),
        non_success_control_abort=sum(row["control_abort"] and not row["success"] for row in complete),
        metrics={name: stats(row.get(name) for row in attempted) for name in METRICS},
    )


def frozen_model_evidence(path):
    """Read the SHA-verified checkpoint and record model, RMS, and semantic fingerprints."""
    import torch
    from quadcopter_waypoint.landing_v2.checkpoint import digest, metadata, validate_checkpoint

    saved = torch.load(path, map_location="cpu", weights_only=False)
    actual = saved["landing_v2"]
    expected = metadata()
    validate_checkpoint(saved, expected)
    for key in ("reward_hash", "reward_event_version", "reward_event_hash"):
        if actual[key] != expected[key]:
            raise ValueError(f"Frozen reward contract differs from evaluation: {key}")
    parameters = saved["model"]
    rms = {key.removeprefix("running_mean_std."): value for key, value in parameters.items()
           if key.startswith("running_mean_std.")}
    return dict(
        model_and_rms_sha256=digest(parameters), input_rms_sha256=digest(rms),
        checkpoint_contract={key: actual[key] for key in (
            "obs_dim", "obs_hash", "action_version", "control_version", "control_hash",
            "reward_hash", "reward_event_version", "reward_event_hash", "physics_hash", "evaluator_hash",
        )},
    )


def archived_reset_history():
    """Check within-cell reset history in the original uncentered PPO archive."""
    source = ROOT.parent / "support_load_ppo_v1/evaluation/main_u020/combined_warm"
    trace = source / "trace.jsonl.gz"
    manifest = json.loads((source / "manifest.json").read_text())
    boundaries = []
    omega = None
    first = True
    with gzip.open(trace, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if first and omega is not None:
                seen = math.hypot(*row["observation"][0][18:21])
                boundaries.append(dict(previous_rps=omega, initial_rps=seen, abs_delta_rps=abs(seen - omega)))
            first = any(s["success_event"][0] or s["failed_terminal_event"][0] for s in row["physics"])
            if first:
                omega = row["physics"][-1]["angular_speed"][0]
    return dict(source=str(trace), source_commit=manifest["source_commit"], boundaries=boundaries,
                matches=sum(b["abs_delta_rps"] <= 1e-6 and b["initial_rps"] > 1e-6 for b in boundaries))


def build_summary():
    """Reconcile the registration, complete traces, checkpoint/file hashes and budget."""
    plan = json.loads((BENCH / "plan.json").read_text())
    attempts, cells, evidence, last_cell, problems = journal()
    launch_code = int((ROOT / "launch-exit.txt").read_text())
    runtime_path = RUN / "summary.json"
    runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
    technical = launch_code != 0 or not runtime.get("run_completed") or "session_end" not in evidence
    specs = plan["rows"]
    totals = defaultdict(Counter)
    for name in ("diagnostic", "nominal", "screen"):
        totals[name].update({key: 0 for key in ("attempts", "reserved", "invoked", "returned",
                                               "completed", "incomplete")})
    if technical and all("terminal" in entry for entry in attempts.values()):
        spec = last_cell or specs[0]
        seed = next((seed for seed in spec["seeds"] if (spec["label"], seed) not in attempts), None)
        if (seed is not None and spec["label"] not in cells) or not attempts:
            # A failed launch or initial reset gets one charged attempt even before an admit hook.
            attempts[(spec["label"], seed)] = dict(invoked=0, returned=0, reserved=250,
                                                  startup_failure=True)
    rows_out, panels = [], defaultdict(dict)
    command = None
    previous_solved_omega = None
    execution_commit = (ROOT / "execution_commit.txt").read_text().strip()
    for spec in specs:
        group, label, profile, seeds = (spec[key] for key in ("group", "label", "profile", "seeds"))
        run_label = "screen_" + label if group == "screen" else label
        steps = trace_steps(run_label, problems)
        panel_rows = []
        for seed in seeds:
            row = dict(group=group, profile=profile, label=label, scenario_seed=seed,
                       strategy="public_constant_negative" if "public_action" in spec else "frozen_u020")
            a = attempts.pop((run_label, seed), None)
            if a is None:
                stop = evidence.get("session_end", {}).get("status")
                row.update(status="NOT_RUN", not_run_reason=(
                    "technical_stop" if technical else "scene_validation_blocked"
                    if stop == "SCENE_VALIDATION_BLOCKED" else "nominal_gate_or_safety_stop"
                    if stop == "NOMINAL_NOT_ACCEPTED" else "preceding_screen_gate_or_safety_stop"
                ))
            else:
                if a["invoked"] > 250 or a["returned"] > a["invoked"]:
                    raise ValueError("Budget mismatch")
                total = totals[group]
                total.update(attempts=1, reserved=a["reserved"], invoked=a["invoked"], returned=a["returned"])
                row.update(transitions_invoked=a["invoked"], transitions_returned=a["returned"],
                           transitions_reserved=a["reserved"])
                captured = [step for _, step in zip(range(a["returned"]), steps)]
                row["policy_steps_in_trace"] = len(captured)
                if "terminal" in a and (len(captured) == a["returned"] or not technical):
                    row.update(status="COMPLETED", **episode_metrics(a["terminal"], captured))
                    total["completed"] += 1
                    # The body-frame angular norm is invariant to the frame change at reset.
                    observed_omega = math.hypot(*captured[0]["observation"][0][18:21])
                    row.update(
                        reset_observed_body_speed_mps=math.hypot(*captured[0]["observation"][0][15:18]),
                        reset_observed_body_angular_norm_rps=observed_omega,
                        previous_solved_body_angular_norm_rps=previous_solved_omega,
                        reset_angular_norm_matches_previous=(
                            previous_solved_omega is not None and observed_omega > 1e-6
                            and abs(observed_omega - previous_solved_omega) <= 1e-6
                        ),
                    )
                    previous_solved_omega = captured[-1]["physics"][-1]["angular_speed"][0]
                    if group == "diagnostic":
                        row["first_public_observation"] = captured[0]["observation"][0]
                        row["first_public_action"] = captured[0]["action"][0]
                        row["terminal_observation"] = a["terminal"]["terminal_observation"]
                else:
                    reason = "startup_failure" if a.get("startup_failure") else "technical_interruption"
                    if "terminal" in a:
                        reason = "terminal_trace_incomplete"
                        row["unverified_terminal"] = a["terminal"]
                    row.update(status="INCOMPLETE", reason=reason, failure_category="technical",
                               success=False, completion_time_s=10., completion_time_margin_s=0.)
                    total["incomplete"] += 1
            panel_rows.append(row)
        if next(steps, None) is not None:
            problems.append(f"{label}: trace contains steps beyond journal returns")
        panels[group][label] = summarize_cell(panel_rows, cells.get(run_label))
        manifest_path = RUN / run_label / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if (manifest["source_commit"] != execution_commit or manifest["physics"] != "cpu"
                    or manifest["oracle_state"] or manifest["torch_threads"] != 1
                    or manifest["profile_config"] != plan["profiles"][profile]
                    or manifest["config"]["scenario_seeds"] != seeds):
                raise ValueError(f"Frozen execution manifest mismatch for {label}")
            if command is not None and command != manifest["command"]:
                raise ValueError("Cells have different recorded invocation arguments")
            command = manifest["command"]
            raw = json.loads((manifest_path.parent / "summary.json").read_text())
            if (raw["simulator_transitions"] != sum(r.get("transitions_returned", 0) for r in panel_rows)
                    or raw["episodes"] != len([r for r in panel_rows if r["status"] == "COMPLETED"])):
                raise ValueError(f"Runner summary and journal mismatch for {label}")
        rows_out.extend(panel_rows)
    if attempts or len(rows_out) != 388 or sum(c["reserved"] for c in totals.values()) > 97000:
        raise ValueError("Unregistered or over-budget evaluation")
    if not technical and problems:
        raise ValueError(f"Completed run has unmatched evidence {problems}")
    neg = evidence.get("scene_validation", {}).get("checks", {}).get("outside_slab_miss")
    if neg:
        panels["diagnostic"]["slab_negative"]["status"] = "EXPECTED_FAILURE_VERIFIED"
    nominal_passed = all(panel["status"] == "PASS" for panel in panels["nominal"].values())
    old_budgets = {}
    for name, pre in plan["old_budgets"].items():
        path = Path(name)
        unchanged = file_sha(path) == pre["sha256"] and path.stat().st_mtime_ns == pre["mtime_ns"]
        if not unchanged:
            raise ValueError(f"Historical budget changed: {name}")
        old_budgets[name] = dict(pre, unchanged=True)
    verified_checkpoint_sha = file_sha(Path(plan["checkpoint"]))
    if verified_checkpoint_sha != plan["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint changed")
    summary = dict(
        status="TECHNICAL_STOP" if technical else evidence["session_end"]["status"],
        qualification="SIM_MODEL_ONLY", nominal_accepted=nominal_passed and not technical,
        start_commit=plan["start_commit"], execution_commit=execution_commit,
        plan_sha256=file_sha(BENCH / "plan.json"), checkpoint=plan["checkpoint"],
        checkpoint_sha256=verified_checkpoint_sha, config_sha256=plan["config_sha256"],
        **frozen_model_evidence(plan["checkpoint"]),
        archived_reset_history=archived_reset_history(),
        launch=dict(argv=command, exit_code=launch_code, retries=0,
                    start=(ROOT / "launch-start.txt").read_text().strip(),
                    end=(ROOT / "launch-end.txt").read_text().strip(),
                    runtime_error=runtime.get("runtime_error")),
        evidence=evidence, panels=panels, geometry=geometry_summary(),
        geometry_sha256=file_sha(ROOT / "geometry.json"), audit_problems=problems,
        budgets=dict(caps=plan["cap"], actual=totals, total=sum(totals.values(), Counter()),
                     ppo=0, teacher=0, bc=0, historical=old_budgets),
    )
    return summary, rows_out


def main():
    """Validate all results, then create summarized JSON and CSV in a fresh destination."""
    summary, rows = build_summary()
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else BENCH
    with (dest / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (dest / "episodes.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v
                          for k, v in row.items()} for row in rows)
    print(json.dumps(dict(status=summary["status"], budget=summary["budgets"]["actual"]), indent=2))


if __name__ == "__main__":
    main()
