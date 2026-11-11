"""Train a schema-sized stock policy from public successful flight segments, at most 30 epochs."""

import json
import traceback
from pathlib import Path
from _runtime import launch_worker, bootstrap

launch_worker("bc")


def options(parser):
    """Require actual teacher data and a bounded epoch count."""
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)


args, app, env = bootstrap(options)


def main():
    """Fit RMS on training scenes only, select by held-out episode MSE and evaluate closed loop."""
    import torch
    from quadcopter_waypoint.landing_v2.checkpoint import (
        build_model,
        save_policy,
        metadata,
        FrozenPolicy,
    )
    from quadcopter_waypoint.landing_v2.runner import evaluate

    assert 0 < args.epochs <= 30
    torch.set_num_threads(1)
    torch.manual_seed(42)
    dataset = torch.load(args.dataset, map_location="cpu", weights_only=False)[
        "episodes"
    ]
    parts = {}
    for split in ("train", "validation"):
        eligible = [d for d in dataset if d["success"] and d["split"] == split]
        parts[split] = (
            torch.cat([d["observation"][d["flight"]] for d in eligible]),
            torch.cat([d["action"][d["flight"]] for d in eligible]),
        )
    model = build_model()
    model.running_mean_std.train()
    with torch.no_grad():
        model.running_mean_std(parts["train"][0])
    model.running_mean_std.eval()
    optimizer = torch.optim.Adam(model.a2c_network.parameters(), lr=1e-3)
    history = []
    best = float("inf")
    meta = metadata(env.unwrapped.cfg.to_dict())
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.running_mean_std.eval()
        order = torch.randperm(len(parts["train"][0]))
        losses = []
        for indices in order.split(1024):
            x, y = [v[indices] for v in parts["train"]]
            output = model(dict(obs=x, is_train=True, prev_actions=y, rnn_states=None))[
                "mus"
            ]
            loss = (output - y).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            x, y = parts["validation"]
            pred = model(dict(obs=x, is_train=True, prev_actions=y, rnn_states=None))[
                "mus"
            ]
            val = float((pred - y).square().mean())
        history.append(
            dict(epoch=epoch, train_mse=sum(losses) / len(losses), validation_mse=val)
        )
        if val < best:
            best = val
            save_policy(
                args.output_dir / "best_bc.pth",
                model,
                meta,
                extra=dict(bc_epoch=epoch, bc_optimizer=optimizer.state_dict()),
            )
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    policy = FrozenPolicy(args.output_dir / "best_bc.pth", expected=meta)
    results = [
        evaluate(env, p, policy, 32, 2000, args.output_dir / p, log_mode="train")
        for p in ("approach_static", "moving_warm", "rotating_warm", "combined_warm")
    ]
    return dict(
        run_completed=True,
        epochs=args.epochs,
        best_validation_mse=best,
        train_samples=len(parts["train"][0]),
        heldout_samples=len(parts["validation"][0]),
        checkpoint=str(args.output_dir / "best_bc.pth"),
        roundtrip=policy.validation,
        closed_loop=results,
        teacher_attempts=len(dataset),
    )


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
