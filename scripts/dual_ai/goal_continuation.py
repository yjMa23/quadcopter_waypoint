"""Read the owner-selected software successor for the active research campaign."""
from pathlib import Path
import re

from .state import read_json


def active_policy(runtime):
    """Return the owner policy path and contents for the currently active campaign."""
    runtime = Path(runtime)
    campaign = runtime.parent / "rl_campaign"
    try:
        control = read_json(campaign / "control.json")
        if control.get("mode") != "active" or not control.get("successor_config_path"):
            return None
        path = (runtime.parent.parent / control["successor_config_path"]).resolve()
        if not path.is_relative_to(campaign.resolve()):
            raise ValueError("Successor configuration is outside the campaign")
        policy = read_json(path)
    except FileNotFoundError:
        return None
    if not policy.get("goal_id") or policy["goal_id"] != control.get("current_goal"):
        return None
    return path, policy


def configured_request(runtime):
    """Return the current goal's exact approval reference, or None when disabled."""
    active = active_policy(runtime)
    if active is None:
        return None
    _, policy = active
    request = policy.get("automatic_request")
    if request is None:
        return None
    if (not isinstance(request, dict) or set(request) != {"action", "request_id", "approval_sha256", "goal_id"}
            or request["action"] != "submit_after" or request["goal_id"] != policy["goal_id"]
            or not re.fullmatch(r"hdo-[a-f0-9]{64}", str(request["request_id"]))
            or not re.fullmatch(r"[a-f0-9]{64}", str(request["approval_sha256"]))):
        raise ValueError("Invalid scoped automatic software successor")
    return request
