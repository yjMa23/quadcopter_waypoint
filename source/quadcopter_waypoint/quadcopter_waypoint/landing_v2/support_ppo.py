"""Hash-bound support PPO parent diagnostics and paired promotion gates; no simulator imports."""

from copy import deepcopy
import csv
import gzip
import json
import math
import os

import torch


def support_guard(probe, kl, protocol):
    """Apply only preregistered flight and cumulative parent KL limits; labels never enter guards."""
    if (not math.isfinite(probe["parent_kl"])
            or (kl["flight_samples"] and not math.isfinite(kl["flight_mean"]))):
        raise ValueError("Non-finite support PPO guard diagnostic")
    if (probe["parent_kl"] > protocol["guard"]["stop_parent_kl"]
            or (kl["flight_samples"] and kl["flight_mean"] > protocol["guard"]["stop_flight_kl"])):
        return "LEARNING_GUARD_STOP"
    return "OK"


class ParentProbe:
    """Deterministic archived raw39D actor-authority observations; never supplies loss labels."""

    def __init__(self, protocol):
        """Validate archive fingerprints and load the complete public-authority selection on CPU."""
        from .checkpoint import build_model, digest
        from .contracts import OBS_SCHEMA
        from .learning_guard import ROOT, file_hash, policy_distribution
        from .training import preserve_training_rng

        self.policy_payload = torch.load(ROOT / protocol["parent_checkpoint"], map_location="cpu", weights_only=False)
        if file_hash(ROOT / protocol["parent_checkpoint"]) != protocol["parent_sha256"]:
            raise ValueError("Parent probe SHA256 mismatch")
        rows, selected, archive = [], [], {}
        supervisor = OBS_SCHEMA.slices["supervisor"]
        for profile in protocol["profiles"]:
            path = ROOT / protocol["baseline"]["root"] / profile / "trace.jsonl.gz"
            fingerprint = file_hash(path)
            if fingerprint != protocol["baseline"]["artifacts"][profile][path.name]:
                raise ValueError("Parent probe archive changed")
            archive[profile] = fingerprint
            with gzip.open(path, "rt") as stream:
                for line_number, line in enumerate(stream):
                    observation = torch.tensor(json.loads(line)["observation"], dtype=torch.float32)
                    if observation.ndim != 2 or observation.shape[1] != 39 or not torch.isfinite(observation).all():
                        raise ValueError("Parent probe requires finite raw39D observations")
                    # The public supervisor one-hot is the same authority mask used by rollout KL.
                    authority = observation[:, supervisor][:, :2].sum(-1) > .5
                    for index in authority.nonzero().flatten().tolist():
                        rows.append(observation[index])
                        selected.append((profile, line_number, index))
        if not rows:
            raise ValueError("Parent probe archive contains no actor-authority observations")
        self.observation = torch.stack(rows)
        self.fingerprint = digest(dict(observation=self.observation, selection=selected, archive=archive))
        self.reference_state = deepcopy(self.policy_payload["model"])
        with preserve_training_rng():
            model = build_model(self.policy_payload["landing_v2"]["params"])
            model.load_state_dict(self.reference_state, strict=True)
            self.mu, self.sigma = policy_distribution(model, self.observation)

    def measure(self, model):
        """Return parent||current Gaussian KL and per-axis raw/clipped mu and sigma drift."""
        from .learning_guard import policy_distribution, rms_summary

        mu, sigma = policy_distribution(model, self.observation)
        mu, sigma = mu.cpu(), sigma.cpu()
        kl = (torch.log(sigma / self.sigma)
              + (self.sigma.square() + (self.mu - mu).square()) / (2 * sigma.square()) - .5).sum(-1)
        return dict(samples=len(mu), parent_kl=float(kl.mean()),
                    mu_mean=mu.mean(0).tolist(), mu_mae_vs_parent=(mu-self.mu).abs().mean(0).tolist(),
                    action_mae_vs_parent=(mu.clamp(-1, 1)-self.mu.clamp(-1, 1)).abs().mean(0).tolist(),
                    sigma_mean=sigma.mean(0).tolist(), sigma_max_abs_change=float((sigma-self.sigma).abs().max()),
                    rms=rms_summary(model, self.reference_state))

    def verify_initialization(self, model, optimizer):
        """Require bitwise full parent/RMS equality, empty Adam and exact raw mu/sigma outputs."""
        from .checkpoint import digest
        from .learning_guard import policy_distribution

        mu, sigma = policy_distribution(model, self.observation)
        error = float((mu.cpu() - self.mu).abs().max())
        if (digest(model.state_dict()) != digest(self.reference_state) or optimizer.state_dict()["state"]
                or error != 0 or not torch.equal(sigma.cpu(), self.sigma)):
            raise ValueError("Parent initialization model/RMS/optimizer/output mismatch")
        return dict(model_exact=True, optimizer_empty=True, raw_mu_max_error=error,
                    raw_sigma_exact=True, samples=len(mu), probe_sha256=self.fingerprint)


def validate_args(args, protocol, role):
    """Require the single warm-start training run or a hash-registered deterministic evaluation panel."""
    from .learning_guard import ROOT, BudgetLedger, file_hash

    root = (ROOT / protocol["output_root"]).resolve()
    if args.device != "cpu" or args.state_source != "sensor_emulated" or args.video:
        raise ValueError("Support PPO requires CPU sensor_emulated without video")
    if role == "ppo":
        if (args.arm != "fixed" or args.variant != "ppo_warm_start" or args.training_seeds != [42]
                or args.updates != 20 or args.resume or args.restore_only or args.num_envs != 16
                or args.sim_device != "cpu" or args.learner_device != "cpu"
                or args.profile != "combined_warm" or args.seed != 42 or args.bc_init
                or args.ppo_warm_start is None
                or args.ppo_warm_start.resolve() != (ROOT / protocol["parent_checkpoint"]).resolve()
                or file_hash(args.ppo_warm_start) != protocol["parent_sha256"]):
            raise ValueError("Support PPO requires one fixed parent-warm-start seed42 N16 20-update run")
        expected = root / "fixed"
    else:
        ledger = BudgetLedger(protocol)
        state = ledger.read()
        candidate = registered_candidate(ledger, state, args.panel)
        start = 2008 if args.panel.startswith("confirm_") else 2000
        if (args.num_envs != 1 or args.episodes != 8 or args.seed != start
                or args.policy != "checkpoint" or args.stage_mode != "learned"
                or args.profiles != protocol["profiles"] or args.compare_checkpoints
                or args.matrix or args.dev_easy or args.reward_check or args.log_mode != "eval"
                or args.checkpoint is None or args.checkpoint.resolve() != root / "fixed" / candidate["checkpoint"]
                or file_hash(args.checkpoint) != candidate["sha256"]):
            raise ValueError("Support PPO evaluation requires its registered N1 panel/checkpoint/hash/seeds")
        expected = root / "evaluation" / args.panel
    if args.output_dir.resolve() != expected:
        raise ValueError("Support PPO output cannot split its global ledger")


def registered_candidate(ledger, state, panel):
    """Read the immutable main plan or unique confirmation lock, rejecting every fallback panel."""
    from .checkpoint import digest
    from .learning_guard import file_hash

    ledger.require_active(state)
    path = ledger.root / "evaluation_plan.json"
    if not path.exists():
        raise ValueError("Evaluation plan is required")
    plan = json.loads(path.read_text())
    if digest(plan) != state["evaluation"].get("plan_sha256"):
        raise ValueError("Evaluation plan fingerprint changed")
    if panel.startswith("main_"):
        matches = [c for c in plan["candidates"] if c["panel"] == panel]
        if matches and any(state["evaluation"]["panels"].get(c["panel"], {}).get("status") != "COMPLETE"
                           for c in plan["candidates"] if c["update"] < matches[0]["update"]):
            raise ValueError("Development panel order requires earlier candidates first")
    else:
        selection = state["evaluation"].get("selection")
        matches = ([plan["parent"]] if panel == "confirm_parent" else [selection]) if selection and panel in ("confirm_parent", "confirm_candidate") else []
        if panel == "confirm_candidate" and state["evaluation"]["panels"].get("confirm_parent", {}).get("status") != "COMPLETE":
            raise ValueError("Frozen parent confirmation must complete first")
    if len(matches) != 1:
        raise ValueError("Unknown or unselected support PPO panel")
    candidate = matches[0]
    if file_hash(ledger.root / "fixed" / candidate["checkpoint"]) != candidate["sha256"]:
        raise ValueError("Registered checkpoint SHA256 changed")
    return candidate


def panel_result(rows, protocol, baseline_keys=(), bc_keys=(), confirm=False, parent_result=None):
    """Audit full panels, retain all27/all6 development successes, and compare paired new seeds."""
    start = 2008 if confirm else 2000
    keys = [(r["profile"], int(r["scenario_seed"])) for r in rows]
    complete = len(keys) == 32 and set(keys) == {(p, s) for p in protocol["profiles"] for s in range(start, start+8)}
    success = {key for key, row in zip(keys, rows) if row["success"]}
    counts = {p: sum(key[0] == p for key in success) for p in protocol["profiles"]}
    baseline, bc = {tuple(k) for k in baseline_keys}, {tuple(k) for k in bc_keys}
    fatal = sum(r["reason"] == "fatal" for r in rows)
    premature = sum(r["reason"] == "premature_estimated_handover" for r in rows)
    abort = sum(bool(r.get("control_abort")) and not r["success"] for r in rows)
    safe = fatal == premature == abort == 0
    if confirm:
        qualified = complete and safe and (parent_result is None or (
            len(success) >= parent_result["total_success"] and all(counts[p] >= parent_result["success_by_profile"][p] for p in counts)))
    else:
        qualified = complete and safe and len(success) >= 29 and baseline <= success and bc <= success and len(success-baseline) >= 2
    return dict(status="COMPLETE" if complete else "INCOMPLETE", episodes=len(rows), qualified=qualified,
                total_success=len(success), success_by_profile=counts, fatal=fatal, premature=premature,
                control_abort=abort, retained_keys=sorted(success & baseline), lost_keys=sorted(baseline-success),
                new_keys=sorted(success-baseline), mean_completion_time=sum(float(r["elapsed_s"]) if r["success"] else 10. for r in rows)/32)


def freeze_plan(protocol):
    """Freeze only completed, guard-passing u010/u020 and current-contract u000, once training stops."""
    from .checkpoint import digest
    from .learning_guard import BudgetLedger, file_hash

    ledger = BudgetLedger(protocol)
    with ledger.transaction() as state:
        ledger.require_active(state)
        arm = state["arms"]["fixed"]
        if arm["status"] not in ("BUDGET_COMPLETE", "LEARNING_GUARD_STOP"):
            raise ValueError("Training must finish before freezing candidates")
        path = ledger.root / "evaluation_plan.json"
        if path.exists():
            plan = json.loads(path.read_text())
            if digest(plan) != state["evaluation"].get("plan_sha256"):
                raise ValueError("Evaluation plan changed")
            return plan
        records = [json.loads(line) for line in (ledger.root / "fixed/checkpoints.jsonl").read_text().splitlines()]
        candidates = []
        for update in protocol["evaluation"]["candidates"]:
            match = [r for r in records if r["update"] == update]
            if len(match) == 1 and update <= arm["completed_updates"]:
                row = match[0]
                checkpoint = ledger.root / "fixed" / row["checkpoint"]
                if row.get("technical_pass") and row.get("kl_pass") and checkpoint.is_file() and file_hash(checkpoint) == row["sha256"]:
                    candidates.append(dict(update=update, checkpoint=checkpoint.name, sha256=row["sha256"], panel=f"main_u{update:03d}"))
        parent = ledger.root / "fixed/u000.pth"
        parent_records = [r for r in records if r["update"] == 0]
        if len(parent_records) != 1 or parent_records[0].get("sha256") != file_hash(parent):
            raise ValueError("Frozen u000 checkpoint SHA256 changed or absent")
        plan = dict(protocol_id=protocol["protocol_id"], source=state["source"], protocol_sha256=digest(protocol),
                    candidates=candidates, parent=dict(update=0, checkpoint=parent.name, sha256=file_hash(parent)),
                    baseline_success_keys=state["baseline"]["success_keys"], bc_success_keys=state["baseline"]["bc_success_keys"],
                    selection_order=protocol["evaluation"]["selection_order"])
        with path.open("x") as stream:
            json.dump(plan, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        state["evaluation"]["plan_sha256"] = digest(plan)
        return plan


def select_confirmation(ledger, state):
    """Lock one candidate/hash after all development panels pass their fixed audits; no fallback."""
    from .checkpoint import digest

    evaluation = state["evaluation"]
    if "selection" in evaluation:
        return deepcopy(evaluation["selection"])
    plan = json.loads((ledger.root / "evaluation_plan.json").read_text())
    if digest(plan) != evaluation.get("plan_sha256"):
        raise ValueError("Evaluation plan fingerprint changed")
    eligible = []
    for candidate in plan["candidates"]:
        panel = evaluation["panels"].get(candidate["panel"], {})
        if panel.get("status") != "COMPLETE":
            raise ValueError("Incomplete main panels cannot select confirmation")
        result = panel["result"]
        if result["qualified"]:
            eligible.append(dict(candidate, **{k: result[k] for k in ("total_success", "mean_completion_time")}))
    evaluation["selection"] = min(eligible, key=lambda r: (-r["total_success"], r["mean_completion_time"], r["update"])) if eligible else None
    return deepcopy(evaluation["selection"])


def prepare(protocol):
    """Verify frozen baseline assets/contracts and real stock agent initialization without Kit or steps."""
    from .checkpoint import digest, metadata, ppo_warm_start
    from .learning_guard import ROOT, BudgetLedger, file_hash, offline_agent, source_fingerprint, first_minibatch_evidence

    source = source_fingerprint()
    root = ROOT / protocol["output_root"]
    root.mkdir(parents=True, exist_ok=True)
    path = root / "preflight.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["source"] != source or saved["protocol_sha256"] != digest(protocol):
            raise ValueError("Support PPO preflight source/protocol changed")
        return saved
    baseline = protocol["baseline"]
    episodes = ROOT / baseline["episodes"]
    if file_hash(episodes) != baseline["episodes_sha256"]:
        raise ValueError("Support PPO baseline episode fingerprint changed")
    with episodes.open() as stream:
        rows = list(csv.DictReader(stream))
    keys = [(r["profile"], int(r["seed"])) for r in rows]
    successes = sorted(k for k, r in zip(keys, rows) if r["success"] == "True")
    bc = sorted(k for k, r in zip(keys, rows) if r["bc_success"] == "True")
    if (len(keys) != 32 or set(keys) != {(p, s) for p in protocol["profiles"] for s in range(2000, 2008)}
            or len(bc) != 6 or [sum(k[0] == p for k in successes) for p in protocol["profiles"]] != [8, 7, 6, 6]
            or any(r["reason"] not in ("success", "deadline") for r in rows)):
        raise ValueError("Support PPO frozen27/32 baseline contract mismatch")
    probe = ParentProbe(protocol)
    agent, context = offline_agent(protocol, "fixed", root / "preflight/fixed", probe)
    contracts = {}
    for profile in protocol["profiles"]:
        directory = ROOT / baseline["root"] / profile
        for name, fingerprint in baseline["artifacts"][profile].items():
            if file_hash(directory / name) != fingerprint:
                raise ValueError("Support PPO frozen baseline artifact changed")
        manifest = json.loads((directory / "manifest.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        actual = json.loads((directory / "episodes.json").read_text())
        cfg = manifest["config"]
        ppo_warm_start(ROOT / protocol["parent_checkpoint"], agent.model, agent.optimizer, metadata(cfg), protocol)
        if (manifest["source_commit"] != baseline["run_commit"] or manifest["physics"] != "cpu"
                or cfg["scene"]["num_envs"] != 1 or cfg["episode_length_s"] != 10.
                or cfg["sim"]["dt"] != .01 or cfg["decimation"] != 4 or cfg["state_source"] != "sensor_emulated"
                or summary["scenario_seeds"] != list(range(2000, 2008)) or not summary["run_completed"]
                or {(profile, int(r["scenario_seed"])) for r in actual if r["success"]} != {k for k in successes if k[0] == profile}):
            raise ValueError("Support PPO archived execution contract mismatch")
        contracts[profile] = digest(cfg)
    # Freeze mechanism sources separately from the reviewed terminal/reward wiring change.
    import subprocess
    unchanged = [f"source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/{name}.py"
                 for name in ("contracts", "observation", "geometry", "motion", "reference", "supervisor", "backends/isaac")]
    unchanged += ["source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env_cfg.py",
                  "source/quadcopter_waypoint/quadcopter_waypoint/utils/physical_deck_attitude_math.py"]
    for name in unchanged:
        if subprocess.check_output(["git", "diff", baseline["run_commit"], "--", name], cwd=ROOT):
            raise ValueError("Support PPO physical mechanism source changed: " + name)
    # Exercise the actual train-mode model path; only input RMS is frozen.
    agent.set_train()
    observation = probe.observation[:1024]
    with torch.no_grad():
        output = agent.model(dict(obs=observation, is_train=True, prev_actions=torch.zeros(len(observation), 4)))
        check = first_minibatch_evidence(dict(mu=probe.mu[:len(observation)], sigma=probe.sigma[:len(observation)],
                                             old_logp_actions=output["prev_neglogp"].clone()), output)
    agent.assert_input_rms()
    agent.writer.close()
    baseline_record = dict(status="PASS", episodes_sha256=file_hash(episodes), success_keys=successes,
                           bc_success_keys=bc, contracts=contracts, artifacts=baseline["artifacts"])
    saved = dict(source=source, protocol_sha256=digest(protocol), parent_sha256=protocol["parent_sha256"],
                 input_rms_sha256=agent.input_rms_fingerprint, initialization=context["initialization"],
                 probe_sha256=probe.fingerprint, probe_samples=len(probe.observation), baseline=baseline_record,
                 train_mode_forward=check, physical_steps=0, optimizer_steps=0,
                 runtime_contract=dict(episode_length_s=10., policy_dt=.04, max_episode_steps=250))
    with BudgetLedger(protocol).transaction() as state:
        state["baseline"] = baseline_record
    saved = json.loads(json.dumps(saved))
    path.write_text(json.dumps(saved, indent=2))
    return saved
