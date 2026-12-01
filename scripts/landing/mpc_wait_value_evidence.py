"""Record real Isaac intervals and evaluate paired Otter branches independently."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import yaml


SCENES = tuple(f"w{wave}-i{initial}-d090" for wave in (64200, 64201) for initial in (62200, 62201))
CONFIG = Path(__file__).resolve().parents[2] / "configs/landing_v2/evaluator.yaml"


def dump_json(path, value):
    """Create one durable JSON artifact, refusing to replace existing evidence."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def evaluate(rows, end_reason="INCOMPLETE"):
    """Recompute the frozen 089 physical verdict from consecutive 10 ms rows."""
    cfg = yaml.safe_load(CONFIG.read_text())
    support = unloading = retention = 0
    phase = "SUPPORT"
    first = support_tick = None
    peak = None
    verdict = None
    count = 0
    for count, r in enumerate(rows, 1):
        if r["tick"] != count or count > 1000 or not math.isclose(r["time_s"], count/100, abs_tol=1e-8):
            raise ValueError("Missing or misdated 089 physics interval")
        if verdict:
            continue
        force = r["deck_force_n"]
        peak = max(peak, force) if peak is not None else force
        contact = force > cfg["contact_force_n"]
        ground = r["ground_force_n"] > cfg["contact_force_n"]
        e, v = r["proxy_error_deck_m"], r["proxy_velocity_deck_mps"]
        if contact and first is None:
            first = dict(tick=count, qualified=r.get("qualified_first_contact") is True,
                         identity=r.get("first_foot_identity"), normal_mps=r.get("first_foot_normal_velocity_mps"),
                         tangent_mps=r.get("first_foot_tangential_speed_mps"))
        hard = contact and (force > cfg["hard_force_n"] or force*.01 > cfg["hard_impulse_ns"] or
                            abs(v[2]) > cfg["hard_normal_speed_mps"] or -e[2] > cfg["fatal_penetration_m"])
        fatal = (ground or hard or (not r["footprint_inside"] and e[2] < 0) or
                 not cfg["min_crash_height_m"] <= r["robot_z_m"] <= cfg["max_flight_height_m"] or
                 math.hypot(*r["robot_xy_from_origin_m"]) > cfg["max_xy_distance_m"])
        safe = (contact and not ground and r["footprint_inside"] and not hard and
                math.hypot(*e[:2]) < cfg["success_radius_m"] and -e[2] <= cfg["success_penetration_m"] and
                abs(v[2]) < cfg["safe_normal_speed_mps"] and math.hypot(*v[:2]) < cfg["safe_tangent_speed_mps"] and
                r["body_angular_speed_radps"] < cfg["safe_angular_speed_rps"] and
                r["body_deck_angle_rad"] < math.radians(cfg["safe_body_deck_angle_deg"]) and
                r["body_up_world_z"] > cfg["safe_world_up"])
        if fatal:
            verdict = "FATAL"
            continue
        if phase == "SUPPORT":
            support = support + 1 if safe else 0
            if support >= round(100*cfg["support_s"]) and support_tick is None:
                support_tick = count
            if not r["applied_terminal"]:
                continue
            if support < round(100*cfg["support_s"]):
                verdict = "PREMATURE_HANDOVER"
                continue
            phase = "UNLOAD"
        if phase == "UNLOAD":
            if not contact:
                verdict = "CONTACT_LOST_DURING_UNLOAD"
            elif r["applied_terminal"]:
                unloading += 1
                if unloading >= round(100*cfg["unload_s"]) and r["applied_scale"] <= 1e-7:
                    phase = "RETAIN"
            continue
        # Validate actual zero wrench during the full common dwell, including its last tick.
        if (not safe or r["applied_scale"] > 1e-7 or
                any(x != 0 for x in (*r["force_flu_n"], *r["torque_flu_nm"]))):
            verdict = "RETENTION_FAILED"
            continue
        retention += 1
        if retention == round(100*cfg["retention_s"]):
            qualified = first and first["qualified"] and first["identity"] and all(
                x is not None and math.isfinite(x) for x in (first["normal_mps"], first["tangent_mps"]))
            verdict = "SUCCESS" if qualified else "FIRST_CONTACT_UNQUALIFIED"
    if verdict is None:
        if count == 1000:
            verdict = "TIMEOUT"
        elif end_reason in {"SUCCESS", "TIMEOUT", "COMPLETE"}:
            verdict = "INCOMPLETE"
        else:
            verdict = end_reason
    return dict(verdict=verdict, ticks=count, first_contact=first, support_tick=support_tick,
                dwell_s=retention/100, peak_deck_force_n=peak, runner_outcome=end_reason)


class BranchJournal:
    """Preserve one started branch and its raw physical intervals and rendered frames."""

    def __init__(self, output_dir, scenario, branch):
        """Open a new branch before reset, using identifiers from the frozen experiment."""
        if scenario not in SCENES or branch not in {"A", "B"}:
            raise ValueError("Unexpected 089 scenario or branch")
        self.directory = Path(output_dir) / scenario / branch
        self.directory.mkdir(parents=True, exist_ok=False)
        dump_json(self.directory/"started.json", dict(scenario=scenario, branch=branch,
                  deadline_s=10, dwell_s=1, evaluator_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest()))
        self.log = (self.directory/"ticks.jsonl").open("x")
        self.count = 0
        self.frames = 0
        self.encoder = None

    def record(self, tick_record):
        """Append a contiguous post-solve record on the original 100 Hz time base."""
        tick = self.count + 1
        if (tick_record["tick"] != tick or tick > 1000 or
                not math.isclose(tick_record["time_s"], tick/100, abs_tol=1e-8)):
            raise ValueError("Expected exactly one fresh physical interval")
        self.log.write(json.dumps(tick_record, allow_nan=False) + "\n")
        self.log.flush()
        self.count = tick

    def frame(self, tick, rgb):
        """Encode a 720p uint8 RGB Isaac frame at reset or the next 50 ms boundary."""
        if tick != 5*self.frames or tick != self.count or rgb.shape != (720,1280,3) or str(rgb.dtype) != "uint8":
            raise ValueError("Misaligned frame or incorrect Isaac render format")
        if self.encoder is None:
            self.encoder = subprocess.Popen(["ffmpeg","-nostdin","-v","error","-n","-f","rawvideo",
                "-pix_fmt","rgb24","-s","1280x720","-r","20","-i","pipe:0","-an","-c:v","libx264",
                "-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",str(self.directory/"isaac.mp4")],
                stdin=subprocess.PIPE)
        self.encoder.stdin.write(rgb.tobytes(order="C"))
        self.frames += 1

    def finish(self, outcome):
        """Close the raw record and return the independent verdict plus video status."""
        self.log.close()
        video_error = None
        if self.encoder:
            try:
                self.encoder.stdin.close()
            except BrokenPipeError:
                video_error = "encoder pipe closed"
            if self.encoder.wait() != 0:
                video_error = "ffmpeg failed"
        with (self.directory/"ticks.jsonl").open() as handle:
            result = evaluate(map(json.loads, handle), outcome)
        result.update(frames=self.frames, video_error=video_error)
        dump_json(self.directory/"result.json",result)
        return result


def summarize(root):
    """Read every start, count interrupted branches and create paired tables and plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = []
    for scene in SCENES:
        pair = {"scenario":scene}
        traces = {}
        for branch in ("A","B"):
            folder = root/scene/branch
            if not (folder/"started.json").is_file():
                pair[branch] = {"verdict":"NOT_STARTED", "started":False}
                continue
            raw = folder/"ticks.jsonl"
            rows = []
            partial = False
            if raw.exists():
                with raw.open() as handle:
                    for line in handle:
                        if not line.endswith("\n"):
                            partial = True
                            break
                        rows.append(json.loads(line))
            old = folder/"result.json"
            reason = json.loads(old.read_text())["runner_outcome"] if old.exists() else "INTERRUPTED"
            pair[branch] = dict(evaluate(rows, reason), started=True, partial_last_row=partial)
            commits = [r for r in rows if r.get("decision_action") == "COMMIT_CURRENT"]
            pair[branch]["commit_tick"] = commits[0].get("decision_tick") if commits else None
            traces[branch] = rows
        pairs.append(pair)
        if traces and any(traces.values()):
            fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8,5), constrained_layout=True)
            for branch, data in traces.items():
                t = [r["time_s"] for r in data]
                axes[0].plot(t, [r["proxy_error_deck_m"][2] for r in data], label=branch)
                axes[1].plot(t, [r["deck_force_n"] for r in data], label=branch)
            axes[0].set(title=scene, ylabel="Proxy gap (m)")
            axes[1].set(xlabel="Time since reset (s)", ylabel="Deck force (N)", xlim=(0,10))
            axes[0].legend()
            fig.savefig(root/scene/"timing.svg")
            plt.close(fig)
        videos = [root/scene/b/"isaac.mp4" for b in ("A","B")]
        combined = root/scene/"paired.mp4"
        if all(v.is_file() for v in videos) and not combined.exists():
            subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-i",str(videos[0]),"-i",str(videos[1]),
                "-filter_complex","[0:v]drawtext=text=A:x=12:y=12:fontsize=30:fontcolor=white[a];"
                "[1:v]drawtext=text=B:x=12:y=12:fontsize=30:fontcolor=white[b];[a][b]hstack=inputs=2",
                "-an","-c:v","libx264","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",str(combined)],
                check=True)
    result = dict(denominator=sum(p[b]["started"] for p in pairs for b in ("A","B")), pairs=pairs)
    dump_json(root/"paired_089.json", result)
    with (root/"paired_089.csv").open("x",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scenario", "A", "B", "A_ticks", "B_ticks","A_dwell_s","B_dwell_s"])
        for p in pairs:
            writer.writerow([p["scenario"],*[p[b].get(k) for k in ("verdict","ticks","dwell_s") for b in ("A","B")]])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    print(json.dumps(summarize(parser.parse_args().run_directory)))
