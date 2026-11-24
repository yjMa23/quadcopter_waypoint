"""Run the preregistered scratch and BC-init stock-PPO pilot within its exact interaction budget."""

import json
import argparse
import traceback
from pathlib import Path
from _runtime import launch_worker, bootstrap

def options(parser):
    """Expose historical pilot options and registered bounded-protocol training arms."""
    parser.add_argument("--sim-device", default="cpu")
    parser.add_argument("--learner-device", default="cpu")
    parser.add_argument(
        "--experiment",
        type=Path,
        default=Path("configs/landing_v2/experiment_pilot.yaml"),
    )
    parser.add_argument("--bc-init", type=Path)
    parser.add_argument("--ppo-warm-start", type=Path)
    parser.add_argument(
        "--variant", choices=("scratch", "bc_init", "ppo_warm_start", "all"), default="all"
    )
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--training-seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--restore-only", action="store_true")
    parser.add_argument("--arm", choices=("adaptive", "fixed"))


launch_worker("ppo", options)


def cuda_physics_hook():
    """Create the new-protocol native completion observer before task construction."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--output-dir", type=Path)
    checked, _ = parser.parse_known_args()
    if checked.experiment is None:
        return None, None
    from quadcopter_waypoint.landing_v2.learning_guard import load_protocol, is_cuda_pilot
    protocol = load_protocol(checked.experiment)
    if not is_cuda_pilot(protocol):
        return None, None
    if checked.output_dir is None:
        raise ValueError("CUDA pilot requires --output-dir")
    from quadcopter_waypoint.landing_v2.cuda_learner_pilot_v1 import PhysicsJournal
    journal = PhysicsJournal(checked.output_dir / "native_physics.jsonl")

    def subscribe():
        """Hold the PhysX completion subscription for the complete worker lifetime."""
        from omni.physx import get_physx_interface
        journal.subscription = get_physx_interface().subscribe_physics_on_step_events(
            journal.on_physics, False, 0)

    return journal, subscribe


physics_journal, after_launch = cuda_physics_hook()
args = app = env = None


def main():
    """Use official wrappers/Runner and stock PPO; record each run's real frames and checkpoint."""
    import torch
    import yaml
    import copy
    from rl_games.common import env_configurations, vecenv
    from rl_games.common.algo_observer import IsaacAlgoObserver
    from rl_games.torch_runner import Runner
    from isaaclab_rl.rl_games import RlGamesGpuEnv
    from quadcopter_waypoint.landing_v2.training import (
        register_agent,
        create_rlgames_wrapper,
    )
    from quadcopter_waypoint.landing_v2.vessel_training_v1 import prepare_vessel_training_profile
    from quadcopter_waypoint.landing_v2.checkpoint import AGENT_CFG, FrozenPolicy
    from quadcopter_waypoint.landing_v2.learning_guard import (
        load_protocol, is_bounded, is_cuda_pilot, BudgetLedger, resolved_params, source_fingerprint,
    )

    torch.set_num_threads(1)
    assert (
        args.num_envs == 16
        and 0 < args.updates <= 500
        and args.sim_device == args.device == "cpu"
    )
    assert all(s in (42, 43) for s in args.training_seeds)
    experiment = load_protocol(args.experiment)
    recovery = is_bounded(experiment)
    ledger = BudgetLedger(experiment) if recovery else None
    if args.bc_init is None and experiment.get("bc_checkpoint"):
        args.bc_init = Path(experiment["bc_checkpoint"])
    if args.variant in ("all", "bc_init") and (
        args.bc_init is None or not args.bc_init.is_file()
    ):
        raise ValueError("The declared BC checkpoint must exist before BC-init PPO")
    runs = []
    variants = ("scratch", "bc_init") if args.variant == "all" else (args.variant,)
    vessel_profile = prepare_vessel_training_profile(
        env.unwrapped,
        experiment,
        repository=Path(__file__).resolve().parents[2],
        bounded=recovery,
    )
    wrapper = create_rlgames_wrapper(env, args.learner_device)
    vecenv.register(
        "IsaacRlgWrapper",
        lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(
            config_name, num_actors, **kwargs
        ),
    )
    env_configurations.register(
        "rlgpu",
        {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: wrapper},
    )
    for variant in variants:
        for seed in args.training_seeds:
            output = args.output_dir if recovery else args.output_dir / f"{variant}_{seed}"
            output.mkdir(parents=True, exist_ok=True)
            if (output / "updates.jsonl").exists():
                raise FileExistsError(
                    "Use a new output directory; retries count against budget"
                )
            params = resolved_params(experiment, args.arm, output) if recovery else yaml.safe_load(AGENT_CFG.read_text())
            params["params"]["seed"] = seed
            cfg = params["params"]["config"]
            cfg.update(
                device=args.learner_device,
                device_name=args.learner_device,
                num_actors=16,
                max_epochs=args.updates,
                train_dir=str(output / "rl_games"),
                full_experiment_name="ppo",
                print_stats=False,
            )
            context = dict(
                env=env,
                wrapper=wrapper,
                output=output,
                bc_init=args.bc_init if variant == "bc_init" else None,
                ppo_warm_start=args.ppo_warm_start if variant == "ppo_warm_start" else None,
                params_before=copy.deepcopy(params["params"]),
                experiment=experiment,
                physics_journal=physics_journal,
                vessel_profile=vessel_profile,
            )
            if recovery:
                context.update(recovery=experiment, ledger=ledger, arm=args.arm,
                               launch_source=source_fingerprint())
            env.unwrapped.cfg.log_mode = "train"
            runner = Runner(IsaacAlgoObserver())
            register_agent(runner, context)
            runner.load(params)
            runner.reset()
            if args.restore_only:
                if args.resume is None:
                    raise ValueError("--restore-only requires --resume")
                agent = runner.algo_factory.create(
                    runner.algo_name, base_name="run", params=runner.params
                )
                agent.restore(str(args.resume))
                return dict(
                    run_completed=True,
                    restore=context["restore_evidence"],
                    new_transitions=0,
                )
            try:
                runner.run(
                    dict(
                        train=True,
                        play=False,
                        sigma=None,
                        **({"checkpoint": str(args.resume)} if args.resume else {}),
                    )
                )
            finally:
                if recovery and "agent" in context:
                    status = ledger.read()["arms"][args.arm]["status"]
                    context["agent"].save_progress("INTERRUPTED" if status == "RUNNING" else status)
            agent = context["agent"]
            agent.save(str(output / "final"))
            policy = FrozenPolicy(output / "final.pth")
            record = dict(
                variant=variant,
                training_seed=seed,
                updates=agent.epoch_num,
                transitions=agent.frame,
                checkpoint=str(output / "final.pth"),
                roundtrip=policy.validation,
            )
            if recovery:
                record.update(arm=args.arm, status=ledger.read()["arms"][args.arm]["status"],
                              completed_updates=agent.completed_updates, launch_source=agent.launch_source)
            (output / "summary.json").write_text(json.dumps(record, indent=2))
            runs.append(record)
    result = dict(
        run_completed=True,
        runs=runs,
        ppo_transitions=sum(x["transitions"] for x in runs),
        teacher_cost_separate=True,
        validation_interactions_separate=True,
        experiment=experiment,
    )
    assert result["ppo_transitions"] <= 768000
    if is_cuda_pilot(experiment):
        arm = ledger.read()["arms"][args.arm]
        actual = {
            "actual_transitions": sum(run["transitions"] for run in runs),
            "completed_updates": sum(run["completed_updates"] for run in runs),
            "optimizer_steps": arm["optimizer_steps"],
        }
        if any(type(arm.get(key)) is not int or arm[key] != value
               for key, value in actual.items()):
            raise ValueError("CUDA run counts disagree with the durable budget ledger")
        result.update(actual)
    return result


result = dict(run_completed=False)
try:
    args, app, env = bootstrap(options, after_launch=after_launch)
    if physics_journal:
        physics_journal.startup(env.unwrapped)
    result = main()
except Exception as error:
    result.update(runtime_error=str(error), traceback=traceback.format_exc())
    if args is not None and args.arm:
        from quadcopter_waypoint.landing_v2.learning_guard import BudgetLedger, load_protocol

        BudgetLedger(load_protocol(args.experiment)).technical_stop(error)
    traceback.print_exc()
finally:
    final_errors = {}
    try:
        if env is not None:
            env.close()
    except Exception as error:
        final_errors["environment_close_error"] = str(error)
    try:
        if physics_journal:
            try:
                final_task = env.unwrapped if env is not None else None
            except Exception:
                final_task = None
            receipt_errors = {key: value for key, value in (
                ("runtime_error", result.get("runtime_error")),
                ("environment_close_error", final_errors.get("environment_close_error")),
            ) if value is not None}
            physics_journal.finalize(final_task, receipt_errors or None)
    except Exception as error:
        final_errors["physics_finalize_error"] = str(error)
    if final_errors:
        result["run_completed"] = False
    result.update(final_errors)
    if args is not None and args.output_dir is not None:
        try:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2))
        except Exception as error:
            result["summary_error"] = str(error)
    try:
        if app is not None:
            app.close()
    except Exception as error:
        final_errors["app_close_error"] = str(error)
    try:
        if physics_journal:
            try:
                final_task = env.unwrapped if env is not None else None
            except Exception:
                final_task = None
            receipt_errors = {key: value for key, value in (
                ("runtime_error", result.get("runtime_error")),
                ("environment_close_error", final_errors.get("environment_close_error")),
                ("app_close_error", final_errors.get("app_close_error")),
            ) if value is not None}
            physics_journal.finalize(final_task, receipt_errors or None)
    except Exception as error:
        final_errors["physics_finalize_error"] = str(error)
    if final_errors:
        result["run_completed"] = False
    result.update(final_errors)
    if args is not None and args.output_dir is not None:
        try:
            if physics_journal:
                args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2))
        except Exception as error:
            result["summary_error"] = str(error)
    print(json.dumps(result), flush=True)
