"""Write deterministic CPU replay diagnostics and the evidence needed to audit them."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import matplotlib
import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "source/quadcopter_waypoint"
sys.path.insert(0, str(SOURCE))

from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA
from quadcopter_waypoint.landing_v2.offline_replay import load_recording, replay

FIELD_LINEAGE = {
    "e_d": "body/deck common epoch, calibrated foot/target positions, geometry -> encoder",
    "u_d": "body/deck common epoch, both omega cross r terms, physical point velocities -> encoder",
    "relative_rot": "body/deck common epoch, relative quaternion as shortest rotation vector -> encoder",
    "deck_normal_w": "deck up in ENU at the common epoch -> encoder",
    "relative_omega_d": "body minus deck angular velocity in D at the common epoch -> encoder",
    "body_v_w": "velocity at canonical body reference point at the common epoch -> encoder",
    "body_omega_b": "body angular velocity expressed in FLU at the common epoch -> encoder",
    "body_up_w": "body up in ENU at the common epoch -> encoder",
    "previous_v_w": "actual applied ENU velocity reference in logged memory snapshot",
    "previous_a_w": "actual applied ENU acceleration reference memory in logged snapshot",
    "stage": "actual limited internal stage in logged memory snapshot",
    "supervisor": "actual estimated state-machine memory in logged snapshot, FLYING/SUPPORT/UNLOADING/RETAIN",
    "contact_estimate": "frozen ObservationProvider with aligned fresh pose, IMU and executed force",
    "age_s": "decision time minus the earliest lower-bound sample time of the paired poses",
    "valid": "aligned available pose and frozen 120 ms freshness, independent of load availability",
    "remaining_s": "planned task start on logger clock plus frozen 10 s deadline minus decision time",
}


def _write_json(path, value):
    """Write stable, strict JSON for machine comparison."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _field_table():
    """Map each zero-based frozen index to its field, units and evidence source."""
    fields = []
    for field in OBS_SCHEMA.fields:
        span = OBS_SCHEMA.slices[field.name]
        for component, index in enumerate(range(span.start, span.stop)):
            fields.append(dict(index=index, field=field.name, component=component, unit=field.unit,
                               frame=field.frame, source=FIELD_LINEAGE[field.name]))
    return dict(schema_hash=OBS_SCHEMA.hash, fields=fields)


def _fingerprints(manifest, cfg):
    """Fingerprint the admitted input, contracts and exact CPU implementation."""
    package = SOURCE / "quadcopter_waypoint"
    paths = [
        Path(__file__), ROOT / "configs/landing_v2/obs_schema_v2.json", ROOT / "configs/landing_v2/evaluator.yaml",
        *(package / "landing_v2" / f"{name}.py"
          for name in ("offline_replay", "geometry", "contracts", "observation", "supervisor")),
        package / "utils/physical_deck_attitude_math.py",
    ]
    return dict(
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        input_sha256=cfg["input"]["sha256"],
        schema_hash=OBS_SCHEMA.hash,
        files_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        runtime=dict(device="cpu", python=platform.python_version(),
                     torch=torch.__version__, matplotlib=matplotlib.__version__),
    )


def _plot(path, rows, summary):
    """Plot measured age limits and timing evidence for the first non-calibration sequence."""
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, (events, ages) = plt.subplots(2, 1, sharex=True, figsize=(9.6, 5.1), layout="constrained")
    name = next((r["segment"] for r in rows if r["split"] != "calibration"), rows[0]["segment"] if rows else None)
    selected = [r for r in rows if r["segment"] == name]
    t = [r["elapsed_ns"] / 1e6 for r in selected]
    fig.suptitle(f'{summary["data_kind"]} replay · {name or "No decisions"}', weight="bold")
    colors = ("#255c99", "#128276", "#9c4f13", "#9c3654")
    channels = ["pose_valid", "load_valid", "contact_estimate", "qualified_support", "handover"]
    for i, key in enumerate(channels):
        values = [None if r[key] is None or key == "qualified_support" and not r["load_valid"]
                  else i + (0.55 if r[key] else 0) for r in selected]
        events.step(t, values, where="post", color=colors[i % 4], lw=1.4)
        events.scatter(t, values, s=7, color=colors[i % 4])
    events.set_yticks(range(len(channels)), ["Pose valid", "Load valid", "Contact", "Qualified support", "Handover"])
    if selected:
        origin = selected[0]["decision_ns"] - selected[0]["elapsed_ns"]
        for key, color, label in (("first_touch", colors[0], "Ref. first touch"),
                                  ("qualified_support", colors[1], "Ref. sustained load")):
            interval = summary["segments"][name]["scores"][key]["reference_interval_ns"]
            if interval:
                lo, hi = ((ns - origin) / 1e6 for ns in interval)
                events.axvspan(lo, hi, color=color, alpha=.22, label=label)
        if events.get_legend_handles_labels()[0]:
            events.legend(loc="upper left", ncols=2, fontsize=8)
    for name, color in zip(("body", "deck", "imu", "actuator"), colors):
        y = [r["sources"][name]["age_ns"] / 1e6 if name in r["sources"] else None for r in selected]
        ages.plot(t, y, color=color, label=name, marker=".", markersize=3)
    ages.axhline(30, color="#555555", ls="--", lw=.8, label="30 ms load limit")
    ages.axhline(120, color="#888888", ls=":", lw=.8, label="120 ms pose limit")
    ages.set(xlabel="Time from segment start (ms)", ylabel="Source age bound (ms)")
    ages.legend(loc="upper left", ncols=3, fontsize=8)
    for ax in (events, ages):
        ax.grid(axis="x", color="#dadada", lw=.55)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=144)
    plt.close(fig)


def main():
    """Read one frozen manifest and write a fresh output directory or return a CLI error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Output directory already exists")
    try:
        cfg, recording = load_recording(args.manifest)
        rows, summary = replay(cfg, recording)
        args.output_dir.mkdir(parents=True)
        _write_json(args.output_dir / "field_sources.json", _field_table())
        _write_json(args.output_dir / "fingerprints.json", _fingerprints(args.manifest, cfg))
        with (args.output_dir / "diagnostics.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        _plot(args.output_dir / "timeline.png", rows, summary)
        _write_json(args.output_dir / "summary.json", summary)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(f'{summary["data_kind"]} {len(rows)} decisions, {summary["observation_evidence"]}, {summary["real_replay"]}')


if __name__ == "__main__":
    main()
