"""Owner-side normal Git delivery of an independently accepted RL stage."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .state import file_lock, read_json, write_json


def git(repo, *args):
    """Run Git in repo without prompting and return stripped stdout on success."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_NO_REPLACE_OBJECTS="1")
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True,
                                   env=env, timeout=600).strip()


def object_sources(candidate):
    """Follow frozen local clone contracts to read all shallow parents in place."""
    repo = candidate.resolve()
    sources = []
    while True:
        objects = git(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects")
        if objects in sources or "\n" in objects:
            raise ValueError("Invalid candidate ancestry")
        sources.append(objects)
        if git(repo, "rev-parse", "--is-shallow-repository") == "false":
            return sources
        contract = read_json(repo.parent / "contract.json")
        repo = Path(contract["repository"]).resolve(strict=True)


def deliver(runtime, review, milestone, receipt, *, https=False):
    """Publish one owner-approved immutable tree, serialize retries and verify the ref."""
    policy = milestone["git_delivery"]
    branch = policy["branch"]
    if (not branch.startswith("rl/") or policy["push"] is not True or
            policy["verify_remote_sha"] is not True or policy["force_push"] is not False or
            policy["merge"] is not False or review["goal_id"] != milestone["goal_id"] or
            review["software_decision"] not in {"ACCEPT", "ACCEPT_INTERFACE_DIAGNOSTIC"}):
        raise ValueError("Expected independent acceptance and an RL delivery policy")
    remote = policy["remote"]
    if https and remote.startswith("git@github.com:"):
        remote = "https://github.com/" + remote[len("git@github.com:"):]
    ref = "refs/heads/" + branch
    git(runtime, "check-ref-format", ref)
    tree = review["candidate_tree"]
    if not re.fullmatch("[0-9a-f]{40}", tree):
        raise ValueError("Expected an exact reviewed tree")
    with file_lock(runtime / "git_delivery.lock", wait=True):
        if review.get("kind") == "owner_stage":
            stage = review["stage_id"]
            if not re.fullmatch("[A-Za-z0-9_-]+", stage):
                raise ValueError("Invalid owner stage")
            candidate = runtime / "owner-stages" / stage / "candidate"
            commit = commit_approved(candidate, review)
        else:
            stage = review["job_id"]
            if not re.fullmatch("job-[0-9a-f]{64}", stage):
                raise ValueError("Invalid controller job")
            job = runtime / "jobs" / stage
            status = read_json(job / "status.json")
            candidate = job / "candidate"
            commit = review["candidate_commit"]
            if (status["job_id"] != stage or status["state"] != "ACCEPTED" or
                    status["candidate_commit"] != commit or status["candidate_tree"] != tree):
                raise ValueError("Controller and independent review disagree")
        if (not re.fullmatch("[0-9a-f]{40}", commit) or
                git(candidate, "rev-parse", commit + "^{tree}") != tree):
            raise ValueError("Reviewed tree does not match commit")

        before = git(runtime, "ls-remote", "--refs", "--", remote, ref)
        sources = []
        needs_push = before != commit + "\t" + ref
        if needs_push:
            # Resolve depth-one controller parents through their immutable stores; a
            # shallow boundary must never become new history on the remote.
            with tempfile.TemporaryDirectory(dir=runtime) as tmp:
                git(tmp, "init", "-q", "--bare")
                sources = object_sources(candidate)
                (Path(tmp) / "objects/info/alternates").write_text("\n".join(sources) + "\n")
                if before:
                    old, name = before.split("\t")
                    if name != ref or not re.fullmatch("[0-9a-f]{40}", old):
                        raise ValueError("Unexpected remote ref")
                    git(tmp, "merge-base", "--is-ancestor", old, commit)
                git(tmp, "push", "--porcelain", "--no-follow-tags", "--", remote, commit + ":" + ref)
        actual = git(runtime, "ls-remote", "--exit-code", "--refs", "--", remote, ref)
        if actual.splitlines() != [commit + "\t" + ref]:
            raise ValueError("Remote readback disagrees with the accepted commit")
        result = dict(goal_id=review["goal_id"], stage=stage, candidate_tree=tree,
                      candidate_commit=commit, remote=remote, branch=branch,
                      remote_sha=commit, remote_readback_verified=True,
                      software_decision=review["software_decision"],
                      verified_at_utc=datetime.now(timezone.utc).isoformat(),
                      object_stores=len(sources), push_performed=needs_push, status="DELIVERED")
        write_json(receipt, result)
        return result


def commit_approved(candidate, review):
    """Commit the exact pre-reviewed staged tree on its approved parent, once."""
    parent = review["base_commit"]
    if not re.fullmatch("[0-9a-f]{40}", parent):
        raise ValueError("Expected an exact parent")
    head = git(candidate, "rev-parse", "HEAD")
    tree = review["candidate_tree"]
    if head != parent:
        if (git(candidate, "show", "-s", "--format=%P", head) == parent and
                git(candidate, "rev-parse", head + "^{tree}") == tree):
            return head
        raise ValueError("Owner candidate moved since review")
    if git(candidate, "write-tree") != tree:
        raise ValueError("Staged tree differs from independent review")
    # Commit the immutable tree directly so a concurrent index change cannot be published.
    commit = git(candidate, "commit-tree", tree, "-p", parent, "-m", review["subject"])
    git(candidate, "update-ref", "HEAD", commit, parent)
    return commit


def main():
    """Read owner review and milestone paths, deliver the stage and emit its receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "review", "milestone", "receipt"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--https", action="store_true", help="Use GitHub HTTPS for its SSH URL")
    args = parser.parse_args()
    result = deliver(args.runtime, read_json(args.review), read_json(args.milestone),
                     args.receipt, https=args.https)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
