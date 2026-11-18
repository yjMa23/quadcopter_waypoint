"""Unified quota-balanced baseline/checkpoint evaluation through ordinary env.step(action)."""

import json
import traceback
from pathlib import Path
from _runtime import launch_worker, bootstrap

def options(parser):
    """Expose ordinary evaluation options and the preregistered envelope-v1 session."""
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--panel")
    parser.add_argument("--envelope-v1", action="store_true")
    parser.add_argument(
        "--policy",
        choices=("rules", "fixed_stage", "wait", "failure", "checkpoint"),
        default="rules",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--compare-checkpoints", type=Path, nargs="+")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--profiles", nargs="+")
    parser.add_argument("--stage-mode", choices=("learned", "fixed"), default="learned")
    parser.add_argument("--reward-check", action="store_true")
    parser.add_argument("--dev-easy", action="store_true")
    parser.add_argument(
        "--log-mode", choices=("debug", "eval", "train"), default="eval"
    )


launch_worker("evaluation", options)
args, app, env = bootstrap(options)


from quadcopter_waypoint.landing_v2.runner import evaluate

result = dict(run_completed=False)
ledger = None
try:
    if args.envelope_v1:
        import envelope_v1

        envelope_plan = envelope_v1.verify(args, env.unwrapped)
    if args.panel:
        from quadcopter_waypoint.landing_v2.learning_guard import BudgetLedger, load_protocol

        ledger = BudgetLedger(load_protocol(args.experiment))
    policy = args.policy
    if policy == "checkpoint":
        from quadcopter_waypoint.landing_v2.checkpoint import FrozenPolicy, metadata

        policy = FrozenPolicy(
            args.checkpoint, expected=metadata(env.unwrapped.cfg.to_dict()),
            control_parent=(ledger.protocol.get("control_parent") if ledger else None),
            allow_gui_scene_queries=env.unwrapped.sim.has_gui(),
        )
    if args.policy == "checkpoint" and args.stage_mode == "fixed":
        from quadcopter_waypoint.landing_v2.baselines import FixedStagePolicy

        policy = FixedStagePolicy(policy)
    profiles = [] if args.envelope_v1 else args.profiles or (
        [
            "static_easy",
            "translation_easy",
            "heave_easy",
            "approach_static",
            "moving_warm",
            "rotating_warm",
            "combined_warm",
        ]
        if args.matrix
        else [args.profile]
    )
    results = []
    if args.compare_checkpoints:
        from quadcopter_waypoint.landing_v2.checkpoint import FrozenPolicy, metadata
        from quadcopter_waypoint.landing_v2.baselines import FixedStagePolicy

        policies = [("rules", "rules"), ("fixed_stage", "fixed_stage")]
        for path in args.compare_checkpoints:
            neural = FrozenPolicy(path, expected=metadata(env.unwrapped.cfg.to_dict()),
                                  allow_gui_scene_queries=env.unwrapped.sim.has_gui())
            label = path.parent.name
            policies.extend(
                [(label, neural), (label + "_fixed", FixedStagePolicy(neural))]
            )
        for label, chosen in policies:
            for profile in profiles:
                results.append(
                    dict(
                        policy=label,
                        **evaluate(
                            env,
                            profile,
                            chosen,
                            args.episodes,
                            args.seed,
                            args.output_dir / label / profile,
                            args.video,
                            args.log_mode,
                        )
                    )
                )
    else:
        for profile in profiles:
            results.append(
                evaluate(
                    env,
                    profile,
                    policy,
                    args.episodes,
                    args.seed,
                    args.output_dir / profile,
                    args.video,
                    args.log_mode,
                    ledger=ledger,
                    panel=args.panel,
                )
            )
    if args.dev_easy:
        for profile in ("static_easy", "translation_easy", "heave_easy"):
            results.append(
                evaluate(
                    env,
                    profile,
                    "rules",
                    3,
                    145,
                    args.output_dir / ("dev_" + profile),
                    False,
                    args.log_mode,
                )
            )
    if args.reward_check:
        for mode in ("rules", "wait", "failure"):
            results.append(
                evaluate(
                    env,
                    "static_easy",
                    mode,
                    1,
                    145,
                    args.output_dir / ("reward_" + mode),
                    False,
                    args.log_mode,
                )
            )
    result = (envelope_v1.run(env, policy, envelope_plan, args.output_dir)
              if args.envelope_v1 else dict(run_completed=True, results=results))
    if ledger:
        from quadcopter_waypoint.landing_v2.learning_guard import is_target, is_support_ppo, panel_result
        behavioral = None
        if is_target(ledger.protocol) or is_support_ppo(ledger.protocol):
            rows = []
            for profile in profiles:
                rows.extend(dict(row, profile=profile) for row in json.loads(
                    (args.output_dir / profile / "episodes.json").read_text()))
            plan = json.loads((ledger.root / "evaluation_plan.json").read_text())
            if is_support_ppo(ledger.protocol):
                from quadcopter_waypoint.landing_v2.support_ppo import panel_result as support_panel_result
                parent = ledger.read()["evaluation"]["panels"].get("confirm_parent", {}).get("result")
                behavioral = support_panel_result(rows, ledger.protocol, plan["baseline_success_keys"],
                                                 plan["bc_success_keys"], confirm=args.panel.startswith("confirm_"),
                                                 parent_result=parent if args.panel == "confirm_candidate" else None)
            else:
                behavioral = panel_result(rows, ledger.protocol, plan["bc_success_keys"],
                                          extended=args.panel.startswith("extended_"))
            result["behavioral"] = behavioral
        ledger.finish_panel(args.panel, completed=sum(r["episodes"] for r in results),
                            successes=sum(r["agent_success"] for r in results), result=behavioral)
except Exception as error:
    result.update(run_completed=False, runtime_error=str(error), traceback=traceback.format_exc())
    traceback.print_exc()
    if ledger:
        ledger.technical_stop(error)
finally:
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2))
    env.close()
    app.close()
