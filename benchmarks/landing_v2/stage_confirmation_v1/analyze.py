"""Audit stage-confirmation evidence and rebuild paired estimates from either panel."""

import argparse
from collections import Counter
import gzip
import importlib.util
import itertools
import json
import math
from pathlib import Path
import warnings

import numpy as np
from scipy import stats

BENCH = Path(__file__).resolve().parent
METHODS = ("candidate", "fixed-stage", "rules")
PROFILES = ("combined_centered_h090", "combined_centered_tilt5")
PHASES = ("approach", "support", "unload", "hold")
EVENTS = ("touch", "support_confirmed", "supervisor_lock", "unload_start",
          "unload_complete", "zero_output", "hold_start", "hold_complete")
CONTACT = ("normal_mps", "closing_mps", "normal_abs_mps", "tangent_mps", "position_norm_m",
           "lateral_m", "height_m", "angle_rad", "angular_rps", "force_n")
STAT_SEED = 20261119
STAT_RESAMPLES = 10_000

_reference = importlib.util.spec_from_file_location(
    "method_value_analysis", BENCH.parent / "method_value_v1/analyze.py")
old = importlib.util.module_from_spec(_reference)
_reference.loader.exec_module(old)


def scalar_samples(steps):
    """Flatten one-env public steps into scalar, time-ordered physics samples."""
    return [{key: value[0] if isinstance(value, list) else value for key, value in sample.items()}
            for step in steps for sample in step["physics"]]


def supervisor_at(samples, index, lock):
    """Recover the supervisor state after a solved sample from causal dwell and lock indices."""
    if index < 0:
        return "FLYING"  # Reset starts before the first solved interval.
    if lock is not None and index >= lock:
        # The lock sample enters UNLOADING, then 40 subsequent samples advance its timer.
        return "RETAIN" if index - lock >= 40 else "UNLOADING"
    dwell = samples[index].get("estimated_dwell_s")
    if dwell is None:
        return None
    return "SUPPORT" if dwell > 0. else "FLYING"


def peak_sample(samples, indices, verdict_s, phase=None, *, lock=None):
    """Return the earliest force maximum and its applied control evidence, if available."""
    index = max(indices, key=lambda i: samples[i]["force"], default=None)
    if index is None:
        return None
    row = samples[index]
    return dict(
        force_n=row["force"], time_s=old.time_of(index), sample_id=row["sample_id"], phase=phase,
        after_verdict=old.time_of(index) > verdict_s + 1e-7, detected_contact=row["contact"],
        safe_contact=row["safe"], stage=row["stage"], raw_stage_action=row["stage_action"],
        actual_authority=row["actual_authority"], next_authority=row["next_authority"],
        applied_terminal=row["applied_terminal"], aborted=row["aborted"], scale=row["scale"],
        applied_supervisor_state=supervisor_at(samples, index - 1, lock),
        post_sample_supervisor_state=supervisor_at(samples, index, lock),
        qualified_support=row.get("qualified_support"), estimated_dwell_s=row.get("estimated_dwell_s"),
        abort_reason=row.get("abort_reason"),
        applied_reference_enu_mps=row["applied_reference"],
        reference_authoritative=row["actual_authority"] and not row["applied_terminal"],
        applied_force_b_n=row["applied_force_b_n"], applied_torque_b_nm=row["applied_torque_b_nm"],
    )


def force_available(samples, terminal):
    """Return whether the full finite force trace and canonical episode maximum exist."""
    values = [terminal.get("max_force_n"), *(sample.get("force") for sample in samples)]
    return all(value is not None and math.isfinite(value) for value in values)


def phase_evidence(samples, terminal):
    """Derive event/phase SI evidence from solved samples and the canonical episode terminal."""
    touch = old.first_index(samples, lambda s: s["contact"])
    support = old.first_index(samples, lambda s: s["true_support_s"] >= .12 - 1e-9)
    lock = old.first_index(samples, lambda s: not s["next_authority"] and not s["aborted"])
    unload = old.first_index(samples, lambda s: s["applied_terminal"])
    complete = old.first_index(samples, lambda s: s["actual_unload_s"] >= .40 - 1e-9 and s["scale"] <= 1e-7)
    zero = old.first_index(
        samples, lambda s: s["applied_terminal"] and not any(s["applied_force_b_n"] + s["applied_torque_b_nm"])
    )
    hold_start = old.first_index(samples, lambda s: s["zero_output_retention_s"] > 0)
    hold_complete = old.first_index(
        samples, lambda s: terminal["success"] and s["zero_output_retention_s"] >= 1. - 1e-9
    )
    indices = touch, support, lock, unload, complete, zero, hold_start, hold_complete
    events = {key: old.time_of(index) for key, index in zip(EVENTS, indices, strict=True)}
    verdict_s = terminal["elapsed_s"]

    # The evaluator counts the zero-wrench completion interval as unload. Its next
    # solved interval may count as retention, and the public step can outlast a verdict.
    approach_stop = min(index for index in (touch, unload, len(samples)) if index is not None)
    groups = {
        "approach": range(approach_stop),
        "support": range(touch, unload if unload is not None else len(samples)) if touch is not None else (),
        "unload": range(unload, complete + 1 if complete is not None else len(samples)) if unload is not None else (),
        "hold": range(complete + 1, len(samples)) if complete is not None else (),
    }
    if sum(map(len, groups.values())) != len(samples):
        raise ValueError("Solved samples do not form the frozen phase partition")

    measured = force_available(samples, terminal)
    phase_peaks = {key: peak_sample(samples, span, verdict_s, key, lock=lock) if measured else None
                   for key, span in groups.items()}
    # Preserve the through-public-step peak definition, even after a verdict.
    canonical = max((peak for peak in phase_peaks.values() if peak is not None),
                    key=lambda peak: (peak["force_n"], -peak["sample_id"]), default=None)
    if measured and not math.isclose(canonical["force_n"], terminal["max_force_n"], abs_tol=1e-7):
        raise ValueError("Reconstructed peak differs from the canonical episode metric")
    window = None
    if touch is not None and measured:
        span = range(touch, min(touch + 11, len(samples)))
        peak = peak_sample(samples, span, verdict_s, lock=lock)
        window = dict(force_n=peak["force_n"], peak_time_s=peak["time_s"],
                      samples=len(span), full_window=len(span) == 11,
                      end_s=old.time_of(span[-1]))
    boundaries = (0., events["touch"], events["unload_start"], events["unload_complete"],
                  events["hold_complete"])
    durations = {key: right - left if left is not None and right is not None and left <= right else None
                 for key, (left, right) in zip(PHASES, itertools.pairwise(boundaries), strict=True)}
    controls = {}
    for key, span in groups.items():
        stage = [samples[index]["stage"] for index in span]
        authorized_z = [samples[index]["applied_reference"][2] for index in span
                        if samples[index]["actual_authority"] and not samples[index]["applied_terminal"]]
        controls[key] = dict(samples=len(span), stage_mean=float(np.mean(stage)) if stage else None,
                             stage_min=min(stage, default=None), stage_max=max(stage, default=None),
                             reference_z_mean_mps=float(np.mean(authorized_z)) if authorized_z else None)
    observed = samples[touch] if touch is not None else None
    return dict(
        events_s=events, durations_s=durations, phase_peaks=phase_peaks, phase_controls=controls,
        canonical_max_n=terminal.get("max_force_n"), peak=canonical if touch is not None else None,
        contact_window=window, first_contact_safe=observed["safe"] if observed else None,
        contact_detected=touch is not None, force_complete=measured,
        unsafe_contact_samples=sum(s["contact"] and not s["safe"] for s in samples),
        fatal_samples=sum(s.get("fatal", False) for s in samples),
        hard_contact_samples=sum(s.get("hard_deck_contact", False) for s in samples),
        force_over_2_5_n=any(s["force"] > 2.50 for s in samples) if measured else None,
        impulse_over_0_025_ns=any(s["force"] * .01 > .025 for s in samples) if measured else None,
    )


def enrich(row, steps):
    """Audit a settled row against its solved trace and attach phase/quality metrics in place."""
    terminal = row["terminal"]
    samples = scalar_samples(steps)
    row["stage"] = phase_evidence(samples, terminal)
    row["metrics"] = old.audit_episode(terminal, row["initial"], steps, row["seed"],
                                       row["method"] == "fixed-stage",
                                       check_force=row["stage"]["force_complete"])
    contact = row["metrics"]["first_contact"]
    if contact:
        contact["closing_mps"] = max(0., -contact["normal_mps"])
    row.update(status="valid", success=terminal["success"], reason=terminal["reason"])


def paired_interval(values, *, primary):
    """Return the frozen paired BCa or descriptive t interval with any non-estimability reason."""
    confidence = .975 if primary else .95
    method = "BCa" if primary else "paired t"
    bounds, reason = None, None
    if len(values) < 2:
        reason = "fewer than two paired measurements"
    elif primary and max(values) == min(values):
        reason = "degenerate paired differences"
    elif primary:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", stats.DegenerateDataWarning)
            result = stats.bootstrap((np.asarray(values),), np.mean, n_resamples=STAT_RESAMPLES,
                                     confidence_level=confidence, method="BCa",
                                     rng=np.random.default_rng(STAT_SEED))
        bounds = list(map(float, result.confidence_interval))
        if not all(map(math.isfinite, bounds)):
            bounds, reason = None, "nonfinite BCa quantiles"
    elif max(values) == min(values):
        bounds = [values[0], values[0]]
    else:
        bounds = list(map(float, stats.t.interval(confidence, len(values) - 1, loc=np.mean(values),
                                                  scale=stats.sem(values))))
    return dict(method=method, confidence=confidence, bounds=bounds, reason=reason)


def matched_scenario(a, b):
    """Require equal original fingerprints and all realized fields, beyond matching scenario IDs."""
    fields = ("initial", "trajectory", "sensor", "observation")
    return bool(a.get("fingerprint") and a["fingerprint"] == b.get("fingerprint")
                and all(key in a["initial"] and key in b["initial"]
                        and a["initial"][key] == b["initial"][key] for key in fields))


def optional_delta(a, b):
    """Subtract paired optional measurements without imputing either side."""
    return a - b if a is not None and b is not None else None


def pair_cell(rows, method, seeds, *, primary):
    """Compare matching valid episodes; force uses jointly observed contacts independently of outcome."""
    pairs, excluded = [], {}
    outcomes = Counter(both_success=0, both_failure=0, gained=0, lost=0)
    labels = {(True, True): "both_success", (False, False): "both_failure",
              (True, False): "gained", (False, True): "lost"}
    for seed in seeds:
        a, b = (rows.get((label, seed)) for label in ("candidate", method))
        if not all(row and row["status"] == "valid" for row in (a, b)):
            excluded[str(seed)] = "incomplete"
            continue
        if not matched_scenario(a, b):
            excluded[str(seed)] = "fingerprint_mismatch"
            continue
        outcome = labels[a["success"], b["success"]]
        outcomes[outcome] += 1
        ma, mb = a["metrics"], b["metrics"]
        sa, sb = a["stage"], b["stage"]
        ca, cb = ma.get("first_contact") or {}, mb.get("first_contact") or {}
        pa, pb = (side["peak"]["force_n"] if side["peak"] is not None else None for side in (sa, sb))
        pairs.append(dict(
            seed=seed, fingerprint=a["fingerprint"], outcome=outcome,
            time_difference_s=ma["time_score_s"] - mb["time_score_s"],
            candidate_peak_n=pa, control_peak_n=pb, force_difference_n=optional_delta(pa, pb),
            contact={key: optional_delta(ca.get(key), cb.get(key)) for key in CONTACT},
            contact_window_difference_n=optional_delta(
                (sa["contact_window"] or {}).get("force_n"), (sb["contact_window"] or {}).get("force_n")),
            events_s={key: optional_delta(sa["events_s"].get(key), sb["events_s"].get(key)) for key in EVENTS},
            durations_s={key: optional_delta(sa["durations_s"].get(key), sb["durations_s"].get(key))
                         for key in PHASES},
            phase_peaks_n={key: optional_delta((sa["phase_peaks"].get(key) or {}).get("force_n"),
                                               (sb["phase_peaks"].get(key) or {}).get("force_n"))
                           if pa is not None and pb is not None else None for key in PHASES},
        ))
    times = [p["time_difference_s"] for p in pairs]
    common = [p for p in pairs if p["force_difference_n"] is not None]
    forces = [p["force_difference_n"] for p in common]
    effect = old.describe(forces)
    control_mean = old.describe(p["control_peak_n"] for p in common)["mean"]
    interval = paired_interval(forces, primary=True) if primary else None
    bounds = interval and interval["bounds"]
    decision = None
    if primary:
        decision = "unconfirmed"
        if bounds and bounds[1] < 0:
            decision = "reproduced"
        elif bounds and bounds[0] > 0:
            decision = "reversed"
    return dict(
        matched_n=len(pairs), outcomes=dict(outcomes), excluded=excluded, pairs=pairs,
        time_difference_s=old.describe(times), time_interval=paired_interval(times, primary=False),
        common_contact_n=len(common), force_difference_n=effect,
        force_difference_percent=100 * effect["mean"] / control_mean if control_mean else None,
        force_interval=interval, force_decision=decision,
        contact_window_difference_n=old.describe(p["contact_window_difference_n"] for p in pairs),
        **{field: {key: old.describe(p[field][key] for p in pairs) for key in keys}
           for field, keys in (("contact", CONTACT), ("events_s", EVENTS),
                               ("durations_s", PHASES), ("phase_peaks_n", PHASES))},
    )


def slot_key(row):
    """Return the registered method, profile and seed identity of one ledger row."""
    return row["method"], row["profile"], row["seed"]


def registered_slots(manifest):
    """Expand each manifest cell in its frozen execution order."""
    return [(spec["method"], spec["profile"], seed)
            for spec in manifest["cells"] for seed in spec["seeds"]]


def old_manifest():
    """Project the original manifest onto the same two profiles and three methods."""
    source = json.loads((BENCH.parent / "method_value_v1/manifest.json").read_text())
    source["cells"] = [spec for spec in source["cells"]
                       if spec["method"] in METHODS and spec["profile"] in PROFILES]
    return source


def read_ledger(path):
    """Read the deterministic gzip episode ledger from path."""
    with gzip.open(path, "rt") as stream:
        return list(old.json_lines(stream))


def reconstruct_old(root):
    """Check old trace hashes and rederive phase evidence for all 96 development slots."""
    bench = root / "benchmarks/landing_v2/method_value_v1"
    raw = root / "outputs/landing_v2/method_value_v1/evaluation"
    evidence = json.loads((bench / "run_evidence.json").read_text())
    archive = {slot_key(row): row for row in read_ledger(bench / "episodes.jsonl.gz")}
    rows = []
    for method, profile, seed in registered_slots(old_manifest()):
        row = archive[method, profile, seed]
        row["trace_path"] = str(raw / method / profile / "trace.jsonl.gz")
        rows.append(row)
    for path, group in itertools.groupby(rows, key=lambda r: r["trace_path"]):
        path = Path(path)
        label = str(path.parent.relative_to(raw))
        expected = evidence["cell_artifact_sha256"][label][path.name]
        if old.file_sha(path) != expected:
            raise ValueError(f"Old archived trace SHA mismatch: {path}")
        steps = old.trace_rows(path)
        offset = 0
        for row in group:
            start, stop = row["trace_step_start"], row["trace_step_stop"]
            window = list(itertools.islice(steps, stop - offset))
            if (start != offset or len(window) != stop - start or
                    any(s["step"] != index or len(s["physics"]) != 4
                        for index, s in enumerate(window, start))):
                raise ValueError(f"Old archived trace boundary mismatch: {slot_key(row)}")
            offset = stop
            archived_score = row["metrics"]["time_score_s"]
            enrich(row, window)
            if row["metrics"]["time_score_s"] != archived_score:
                raise ValueError(f"Old archived time score mismatch: {slot_key(row)}")
        if next(steps, None) is not None:
            raise ValueError(f"Unaccounted old raw trace rows: {path}")
    return rows


def reconcile_new(manifest, sources):
    """Build an actual-attempt ledger retaining invalid admissions and all missing slots."""
    slots = registered_slots(manifest)
    rows, runs = [], []
    settled, attempted = set(), set()
    for session, raw in enumerate(sources, 1):
        attempts, evidence = old.record_journal(raw)
        runs.append(dict(session=session, root=str(raw), **evidence))
        launch = raw.parent / "launch.jsonl"
        if launch.exists():
            with launch.open() as stream:
                runs[-1]["launch"] = list(old.json_lines(stream))
        worker_summary = raw / "summary.json"
        if worker_summary.exists():
            runs[-1]["worker_summary"] = json.loads(worker_summary.read_text())
        pending = [slot for slot in slots if slot not in settled]
        order = [(*label.split("/", 1), seed) for label, seed in attempts]
        if order != pending[:len(order)]:
            raise ValueError("New raw journal deviates from the frozen pending-slot order")
        runs[-1]["cell_artifact_sha256"] = {}
        for label, admitted in itertools.groupby(attempts, key=lambda key: key[0]):
            method, profile = label.split("/", 1)
            directory = raw / label
            path = directory / "trace.jsonl.gz"
            runs[-1]["cell_artifact_sha256"][label] = {
                p.name: old.file_sha(p) for p in sorted(directory.glob("*")) if p.is_file()
            }
            steps = old.trace_rows(path)
            offset = 0
            for key in admitted:
                seed = key[1]
                original = attempts[key]
                stop = offset + original["returned"]
                row = dict(method=method, profile=profile, seed=seed, session=session,
                           attempt_number=len(rows) + 1, status="invalid", called=original["called"],
                           returned=original["returned"], physics_samples=0,
                           initial=original.get("initial"), terminal=original.get("terminal"),
                           trace_path=str(path), trace_step_start=offset, trace_step_stop=stop)
                if row["initial"]:
                    row["fingerprint"] = row["initial"]["fingerprint"]
                window = []
                try:
                    # Keep readable physics after an interrupted write and preserve budget calls.
                    for step in itertools.islice(steps, original["returned"]):
                        window.append(step)
                    if (len(window) != original["returned"] or
                            any(step["step"] != i or len(step["physics"]) != 4
                                for i, step in enumerate(window, offset))):
                        raise ValueError("Recorded trace step range is incomplete")
                    if row["terminal"] is None or row["initial"] is None:
                        raise ValueError("Admission lacks settled terminal or reset evidence")
                    enrich(row, window)
                    settled.add(slot_key(row))
                except (KeyError, ValueError, OSError, EOFError) as error:
                    row["invalid_reason"] = str(error)
                row["physics_samples"] = sum(len(step["physics"]) for step in window)
                rows.append(row)
                attempted.add(slot_key(row))
                offset = stop
            try:
                if next(steps, None) is not None:
                    raise ValueError(f"Unaccounted raw trace rows: {path}")
            except (OSError, EOFError) as error:
                runs[-1].setdefault("trace_errors", {})[label] = str(error)
    if rows and manifest["budget"]["formal"] != len(slots):
        raise ValueError("Formal budget differs from registered slots")
    for method, profile, seed in slots:
        if (method, profile, seed) not in attempted:
            rows.append(dict(method=method, profile=profile, seed=seed, status="missing",
                             called=0, returned=0, physics_samples=0))
    return rows, runs


def write_ledger(path, rows):
    """Write strict JSONL through deterministic gzip without timestamp or source filename."""
    with path.open("wb") as destination:
        with gzip.GzipFile(fileobj=destination, filename="", mode="wb", mtime=0) as stream:
            for row in rows:
                stream.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())


def cell_summary(rows, planned):
    """Summarize per-slot outcomes, with force restricted to measured contact attempts."""
    valid = [r for r in rows if r["status"] == "valid"]
    stages = [r["stage"] for r in valid]
    peaks = [s["peak"] for s in stages if s["peak"] is not None]
    wins = [r for r in valid if r["success"]]
    losses = [r for r in valid if not r["success"]]
    windows = [s["contact_window"] for s in stages if s["contact_window"] is not None]
    return dict(
        planned=planned, n=len(valid), success=len(wins),
        invalid_attempts=sum(r["status"] == "invalid" for r in rows),
        missing=sum(r["status"] == "missing" for r in rows),
        success_wilson95=old.wilson(len(wins), len(valid)),
        failure_reasons=dict(Counter(r["reason"] for r in losses)),
        failure_phases=dict(Counter(r["metrics"]["failure"]["phase"] for r in losses)),
        time_score_s=old.describe(r["metrics"]["time_score_s"] for r in valid),
        success_time_s=old.describe(r["metrics"]["time_score_s"] for r in wins),
        failure_time_s=old.describe(r["terminal"]["elapsed_s"] for r in losses),
        completion_margin_s=old.describe(10. - r["metrics"]["time_score_s"] for r in valid),
        success_margin_s=old.describe(10. - r["metrics"]["time_score_s"] for r in wins),
        peak_force_n=old.describe(p["force_n"] for p in peaks),
        peak_time_s=old.describe(p["time_s"] for p in peaks),
        peak_stage=old.describe(p["stage"] for p in peaks),
        peak_phases=dict(Counter(p["phase"] for p in peaks)),
        peak_after_verdict=sum(p["after_verdict"] for p in peaks),
        peak_within_touch_010=sum(s["peak"]["time_s"] <= s["events_s"]["touch"] + .1 + 1e-7
                                  for s in stages if s["peak"] is not None),
        contact_window_n=old.describe(w["force_n"] for w in windows),
        truncated_contact_windows=sum(not w["full_window"] for w in windows),
        contact={key: old.describe((r["metrics"]["first_contact"] or {}).get(key) for r in valid)
                 for key in CONTACT},
        events_s={key: old.describe(s["events_s"][key] for s in stages) for key in EVENTS},
        durations_s={key: old.describe(s["durations_s"][key] for s in stages) for key in PHASES},
        phase_peaks_n={key: old.describe((s["phase_peaks"][key] or {}).get("force_n")
                                        for s in stages if s["peak"] is not None) for key in PHASES},
        phase_controls={key: {
            field: old.describe(s["phase_controls"][key][field] for s in stages)
            for field in ("samples", "stage_mean", "stage_min", "stage_max", "reference_z_mean_mps")
        } for key in PHASES},
        predicate_episodes={field: sum(bool(s[field]) for s in stages)
                            for field in ("unsafe_contact_samples", "fatal_samples", "hard_contact_samples",
                                          "force_over_2_5_n", "impulse_over_0_025_ns")},
        first_contact_unsafe=sum(s["first_contact_safe"] is False for s in stages),
        no_detected_contact=sum(not s["contact_detected"] for s in stages),
        force_unavailable_after_touch=sum(s["contact_detected"] and not s["force_complete"]
                                          for s in stages),
    )


def trace_index(profile, seed, by_slot):
    """Return original raw paths and half-open public-step offsets for one scenario."""
    traces = {}
    for method in METHODS:
        row = by_slot[profile].get((method, seed))
        if row and row["status"] == "valid":
            fields = ("trace_path", "trace_step_start", "trace_step_stop", "success", "reason")
            traces[method] = dict(events_s=row["stage"]["events_s"], peak=row["stage"]["peak"],
                                  **{key: row[key] for key in fields})
    return traces


def representative_index(profiles, comparisons, by_slot):
    """Choose median and worst force pairs plus the least-margin candidate using frozen ties."""
    examples = []
    for profile in profiles:
        effects = [p for p in comparisons[f"fixed-stage/{profile}"]["pairs"]
                   if p["force_difference_n"] is not None]
        selections = {}
        if effects:
            median = old.describe(p["force_difference_n"] for p in effects)["median"]
            nearest = min(effects, key=lambda p: (abs(p["force_difference_n"] - median), p["seed"]))
            worst = min(effects, key=lambda p: (-p["force_difference_n"], p["seed"]))
            selections.update(median_paired_force_difference=nearest["seed"],
                              worst_paired_force_difference=worst["seed"])
        candidates = [r for (method, _), r in by_slot[profile].items()
                      if method == "candidate" and r["status"] == "valid"]
        if candidates:
            least = min(candidates, key=lambda r: (10. - r["metrics"]["time_score_s"], r["seed"]))
            selections["least_candidate_deadline_margin"] = least["seed"]
        for label, seed in selections.items():
            examples.append(dict(profile=profile, selection=label, seed=seed,
                                 traces=trace_index(profile, seed, by_slot)))
    return examples


def summarize(manifest, rows, *, primary):
    """Verify budget and reconstruct the panel, contrasts and representatives from its ledger."""
    slots = registered_slots(manifest)
    by_key = {}
    for row in rows:
        key = slot_key(row)
        if key not in slots or row["status"] not in ("valid", "invalid", "missing"):
            raise ValueError(f"Unregistered ledger row: {key}")
        prior = by_key.get(key)
        if prior and (prior["status"] != "invalid" or row["status"] == "missing"):
            raise ValueError(f"A settled or missing slot has a duplicate admission: {key}")
        by_key[key] = row
    if set(slots) != set(by_key):
        raise ValueError("Episode ledger omits registered slots")
    admitted = [r for r in rows if r["status"] != "missing"]
    called, returned, solved = (sum(r[key] for r in admitted)
                                for key in ("called", "returned", "physics_samples"))
    limits = manifest["budget"]
    if (len(admitted) > limits["attempts_cap"] or called > limits["transition_cap"] or
            any(not (0 <= r["returned"] <= r["called"] <= limits["steps_per_attempt"])
                or not (0 <= r["physics_samples"] <= 4 * r["returned"]) for r in admitted)):
        raise ValueError("Frozen run exceeded its attempt, transition or sampling budget")
    count = Counter(r["status"] for r in rows)
    extra = len(admitted) - len(slots) + count["missing"]
    technical_cap = limits.get("technical_cap", limits["attempts_cap"] - limits["formal"])
    if extra > technical_cap:
        raise ValueError("Frozen run exceeded its extra-attempt budget")
    cells, comparisons, by_slot, pairing = {}, {}, {}, {}
    for profile in PROFILES:
        by_slot[profile] = {(method, seed): row for (method, scenario, seed), row in by_key.items()
                            if profile == scenario}
    for spec in manifest["cells"]:
        method, profile, seeds = (spec[key] for key in ("method", "profile", "seeds"))
        label = f"{method}/{profile}"
        cells[label] = cell_summary([row for row in rows if (row["method"], row["profile"]) ==
                                    (method, profile)], len(seeds))
        if method != "candidate":
            comparisons[label] = pair_cell(by_slot[profile], method, seeds,
                                            primary=primary and method == "fixed-stage")
        if method == "candidate":
            for seed in seeds:
                trio = [by_slot[profile].get((label, seed)) for label in METHODS]
                state = "incomplete"
                if all(row and row["status"] == "valid" for row in trio):
                    state = "matched" if all(matched_scenario(trio[0], r) for r in trio[1:]) else "mismatch"
                pairing.setdefault(profile, {})[str(seed)] = state
    decisions = {profile: comparisons[f"fixed-stage/{profile}"]["force_decision"] for profile in PROFILES}
    result = None
    if primary:
        states = Counter(decisions.values())
        result = ("reproduced" if states["reproduced"] == 2 else "partially reproduced"
                  if states["reproduced"] == 1 else "reversed" if states["reversed"] else "unconfirmed")
    return dict(
        budget=dict(planned=len(slots), attempted=len(admitted), valid=count["valid"],
                    invalid_attempts=count["invalid"], missing=count["missing"],
                    extra_episode_attempts=extra,
                    invoked=called, returned=returned, solved_traced=solved,
                    reserved=len(admitted) * limits["steps_per_attempt"]),
        cells=cells, comparisons=comparisons, pairing=pairing,
        force_decision_by_profile=decisions, force_decision=result,
    ), representative_index(PROFILES, comparisons, by_slot)


def write_json(path, value):
    """Write strict indented JSON suitable for exact rebuild comparison."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")



def representative_plot(path, examples):
    """Plot predeclared examples with 100 Hz force, stage and executed ENU reference."""
    if not examples:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(candidate="#006E72", **{"fixed-stage": "#BB4D18"}, rules="#594AA3")
    labels = dict(candidate="u020", **{"fixed-stage": "fixed-stage"}, rules="rules")
    titles = dict(median_paired_force_difference="Median paired force difference",
                  worst_paired_force_difference="Worst paired force difference",
                  least_candidate_deadline_margin="Least u020 deadline margin")
    fig, axes = plt.subplots(len(examples), 3, figsize=(13, 2.3 * len(examples)), squeeze=False,
                             sharex=True, layout="constrained")
    fig.suptitle("Stage confirmation representative scenarios", color="#152B39", weight="bold")
    tracks = {}
    for i, example in enumerate(examples):
        panel = axes[i]
        for method, trace in example["traces"].items():
            key = trace["trace_path"], trace["trace_step_start"], trace["trace_step_stop"]
            if key not in tracks:
                rows = itertools.islice(old.trace_rows(Path(key[0])), key[1], key[2])
                tracks[key] = scalar_samples(rows)
            samples = tracks[key]
            t = (np.arange(len(samples)) + 1) / 100
            signals = ([s.get("force", np.nan) for s in samples], [s["stage"] for s in samples],
                       [s["applied_reference"][2] if s["actual_authority"] and not s["applied_terminal"]
                        else np.nan for s in samples])
            for ax, signal in zip(panel, signals, strict=True):
                ax.plot(t, signal, color=colors[method], linewidth=1.25, label=labels[method])
            peak = trace["peak"]
            if peak:
                panel[0].scatter(peak["time_s"], peak["force_n"], color=colors[method], s=13, zorder=3)
            if method == "candidate":
                event = trace["events_s"]
                if event["touch"] is not None:
                    panel[0].axvspan(event["touch"], event["touch"] + .10, color=colors[method], alpha=.09)
                for boundary in (event["unload_start"], event["unload_complete"]):
                    if boundary is not None:
                        for ax in panel:
                            ax.axvline(boundary, color=colors[method], alpha=.35, linewidth=.65, linestyle="--")
        profile = example["profile"].removeprefix("combined_centered_")
        label = titles[example["selection"]]
        panel[0].set_ylabel(f"{profile} · {example['seed']}\n{label}\nN", fontsize=8)
        panel[1].set_ylim(-.03, 1.05)
        for ax in panel:
            ax.set_xlim(0, 10)
            ax.grid(alpha=.18)
            ax.spines[["top", "right"]].set_visible(False)
    for ax, title in zip(axes[0], ("Deck contact force", "Stage value (held after handover)",
                                 "World up velocity reference (m/s)"),
                         strict=True):
        ax.set_title(title, fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("Simulation time (s)")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    """Rebuild a stage-confirmation analysis from raw runs or compact audited ledgers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, action="append", help="Raw session root, in execution order")
    parser.add_argument("--from-ledger", type=Path, help="Rebuild new outcomes from this ledger")
    parser.add_argument("--old-only", action="store_true", help="Analyze only the development panel")
    parser.add_argument("--old-root", type=Path, help="Source worktree for original raw development traces")
    parser.add_argument("--old-ledger", type=Path, help="Rebuild old outcomes from this ledger")
    parser.add_argument("--plot", action="store_true", help="Draw new representative traces")
    parser.add_argument("--manifest", type=Path, default=BENCH / "manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sum(bool(source) for source in (args.raw, args.from_ledger, args.old_only)) != 1:
        parser.error("provide exactly one of --raw (repeatable), --from-ledger or --old-only")
    if bool(args.old_root) == bool(args.old_ledger):
        parser.error("provide exactly one of --old-root or --old-ledger")
    args.output.mkdir(parents=True, exist_ok=True)
    previous = reconstruct_old(args.old_root.resolve()) if args.old_root else read_ledger(args.old_ledger)
    previous_result, previous_examples = summarize(old_manifest(), previous, primary=False)
    result = dict(old=previous_result)
    examples = dict(old=previous_examples)
    if args.old_root:
        write_ledger(args.output / "old_episodes.jsonl.gz", previous)
    if not args.old_only:
        manifest = json.loads(args.manifest.read_text())
        if args.raw:
            current, evidence = reconcile_new(manifest, [path.resolve() for path in args.raw])
            write_ledger(args.output / "episodes.jsonl.gz", current)
            write_json(args.output / "run_evidence.json", evidence)
        else:
            current = read_ledger(args.from_ledger)
        result["new"], examples["new"] = summarize(manifest, current, primary=True)
    write_json(args.output / "summary.json", result)
    write_json(args.output / "representatives.json", examples)
    if args.plot:
        representative_plot(args.output / "representative_trajectories.png", examples.get("new", []))
    print(json.dumps({panel: row["budget"] for panel, row in result.items()}))


if __name__ == "__main__":
    main()
