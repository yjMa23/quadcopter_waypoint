"""Collect at most 256 complete public-baseline attempts, retaining successful and failed episodes."""

import json
import traceback
from _runtime import launch_worker, bootstrap

launch_worker("teacher")
args, app, env = bootstrap()


def main():
    """Collect moving/rotating/combined traces; BC eligibility excludes failed and authority-taken segments."""
    import torch
    from quadcopter_waypoint.landing_v2.baselines import teacher_action_for_active_rows
    from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA

    task = env.unwrapped
    task.cfg.log_mode = "train"
    data = []
    records = []
    transitions = 0
    for profile, attempts in (
        ("moving_warm", 96),
        ("rotating_warm", 96),
        ("combined_warm", 64),
    ):
        counts = [0] * task.num_envs
        for batch in range(attempts // task.num_envs):
            # One full cohort at a time bounds complete teacher attempts. Early finishers park
            # less than one 10 s task deadline, so they cannot silently collect extra landings.
            seeds = list(
                range(1000 + batch * task.num_envs, 1000 + (batch + 1) * task.num_envs)
            )
            task.set_profile(profile, seeds)
            obs, _ = env.reset(seed=42)
            completed = torch.zeros(task.num_envs, dtype=torch.bool, device=task.device)
            buffers = [[] for _ in counts]
            for step in range(250):
                with torch.no_grad():
                    action = teacher_action_for_active_rows(obs["policy"], completed)
                    for i in range(task.num_envs):
                        if not completed[i]:
                            buffers[i].append(
                                (obs["policy"][i].clone(), action[i].clone())
                            )
                    obs, reward, term, trunc, info = env.step(action)
                transitions += task.num_envs
                for row in info["episodes"]:
                    i = row["env_id"]
                    if completed[i]:
                        raise RuntimeError(
                            "Parking row completed an unbudgeted episode"
                        )
                    episode_id = len(records)
                    records.append(dict(profile=profile, **row))
                    x = torch.stack([x for x, a in buffers[i]]).cpu()
                    y = torch.stack([a for x, a in buffers[i]]).cpu()
                    flight = x[:, OBS_SCHEMA.slices["supervisor"]][:, :2].sum(-1) > 0.5
                    data.append(
                        dict(
                            observation=x,
                            action=y,
                            flight=flight,
                            success=row["success"],
                            scenario_seed=row["scenario_seed"],
                            profile=profile,
                            episode_id=episode_id,
                            split=(
                                "validation"
                                if row["scenario_seed"] % 5 == 0
                                else "train"
                            ),
                        )
                    )
                    completed[i] = True
                    counts[i] += 1
                if completed.all():
                    break
            else:
                raise RuntimeError("Teacher cohort failed its intrinsic deadline")
        print(
            json.dumps(
                dict(
                    profile=profile,
                    attempts=sum(counts),
                    success=sum(
                        x["success"] for x in records if x["profile"] == profile
                    ),
                )
            ),
            flush=True,
        )
    assert len(records) == 256
    torch.save(dict(episodes=data), args.output_dir / "teacher.pt")
    (args.output_dir / "episodes.json").write_text(json.dumps(records, indent=2))
    result = dict(
        run_completed=True,
        attempts=len(records),
        successes=sum(r["success"] for r in records),
        simulator_transitions=transitions,
        eligible_flight_samples=sum(
            int(d["flight"].sum()) for d in data if d["success"]
        ),
        train_scenario_range=[1000, 1127],
        validation_scene_seeds_used=False,
        policy="public_rules",
    )
    return result


result = dict(run_completed=False)
try:
    result = main()
except Exception as error:
    result.update(runtime_error=str(error), traceback=traceback.format_exc())
    traceback.print_exc()
finally:
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    env.close()
    app.close()
