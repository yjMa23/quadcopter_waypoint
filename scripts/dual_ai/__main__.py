"""Expose the bridge's local command and mailbox service interface."""

import argparse
import json
from pathlib import Path
import signal
from uuid import uuid4

from .controller import Controller
from .mailbox import Mailbox
from .phase_admission import claim_foreground, release_foreground
from .state import Blocked, Busy, read_json


def parser():
    """Declare the supported local operations and their required inputs."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runtime", type=Path, default=Path(".dual_ai_runtime"))
    sub = cli.add_subparsers(dest="command", required=True)
    submit = sub.add_parser("submit", help="Freeze a JSON contract and queue one job")
    submit.add_argument("--contract", type=Path, required=True)
    submit.add_argument("--request-id", required=True)
    submit.add_argument("--foreground-owner", help="Dispatch under the named foreground lease")
    status = sub.add_parser("status", help="Read job status or, without a job ID, service status")
    status.add_argument("job_id", nargs="?")
    status.add_argument("--request-id")
    for name in ("cancel", "resume"):
        command = sub.add_parser(name, help=f"Request {name} for one job")
        command.add_argument("job_id")
        command.add_argument("--request-id")
        if name == "resume":
            command.add_argument("--foreground-owner", help="Dispatch under the named foreground lease")
    claim = sub.add_parser("claim-foreground", help="Acquire or renew the foreground lease")
    claim.add_argument("--owner", required=True)
    claim.add_argument("--expires-at", required=True, type=float, help="Absolute Unix timestamp")
    release = sub.add_parser("release-foreground", help="Release the named foreground lease")
    release.add_argument("--owner", required=True)
    run = sub.add_parser("run", help="Process one explicitly queued job in the foreground")
    run.add_argument("job_id")
    serve = sub.add_parser("serve", help="Poll and process locally published mailbox requests")
    serve.add_argument("--instance", help=argparse.SUPPRESS)
    sub.add_parser("start", help="Start one detached mailbox service")
    sub.add_parser("stop", help="Stop the tracked mailbox service cooperatively")
    return cli


def main(argv=None):
    """Run the requested local operation and print its machine-readable response."""
    args = parser().parse_args(argv)
    controller = Controller(args.runtime)
    mailbox = Mailbox(controller)
    command = args.command
    success = True
    try:
        if command == "serve":
            stopping = False

            def request_stop(_signum, _frame):
                """Ask the service and its active job to stop cooperatively."""
                nonlocal stopping
                stopping = True

            signal.signal(signal.SIGTERM, request_stop)
            signal.signal(signal.SIGINT, request_stop)
            mailbox.serve(args.instance, lambda: stopping)
            return 0
        if command in {"start", "stop"}:
            response = mailbox.start() if command == "start" else mailbox.stop()
        elif command == "claim-foreground":
            response = {"ok": True, **claim_foreground(controller.runtime, args.owner, args.expires_at)}
        elif command == "release-foreground":
            release_foreground(controller.runtime, args.owner)
            response = {"ok": True, "owner": args.owner}
        elif command == "status" and args.job_id is None:
            response = mailbox.service_status()
        elif command == "run":
            response = controller.run(args.job_id, mailbox.poll)
            success = response["state"] == "ACCEPTED"
        else:
            request = {
                "request_id": args.request_id or uuid4().hex,
                "action": command,
            }
            if command == "submit":
                request["contract"] = read_json(args.contract)
            else:
                request["job_id"] = args.job_id
            if getattr(args, "foreground_owner", None) is not None:
                request["foreground_owner"] = args.foreground_owner
            response = mailbox.handle(request)
            success = response["ok"]
    except (OSError, ValueError, Busy, Blocked) as exc:
        response = {"ok": False, "error": str(exc)}
        success = False
    print(json.dumps(response, ensure_ascii=True, indent=2))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
