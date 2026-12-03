#!/usr/bin/python3
"""Stage 0009: settle the first 221 command from software-channel receipts."""
from collections import Counter
import hashlib
import importlib.util
import json
import math
import operator
import os
from pathlib import Path
import shutil
import signal
import socket
import sys
import time
import traceback
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch
import uuid


ROOT = Path("/home/wlsea1/.local/state/t3-rl-deployment")
STAGE = ROOT / "campaign/stages/0009"
PRIOR = STAGE.with_name("0008")
BASE = "ccd9aceffe897ee87af8485b3566ed05c772a68a"
GOAL = "RL_MPC_COMMIT_WAIT_VALUE_V1"
KEY = "otter-first-command-causal-receipts-vone"
REG_SHA = "ea3e6ed7aa3456f0da5e905dc9985a42cef5c783c725e3fe3a2678e703088a63"
PRIOR_SHA = "b283de7574aa7076ce670f81f40d1ca670c5742b4eae2a8f4dbf921640c81e67"
WIRE_SHA = "0f61dfd239af8c5793c964546980ca61f77baf1af005474865a6f57d40fd58ff"
SCRIPT = Path(__file__).resolve()
NANOSECOND_WINDOW = 1_000_000_000
SOURCE = "typed_sdk_fixture"
INCOMPLETE = "EVIDENCE_INCOMPLETE"
FAILED = "SOFTWARE_HYPOTHESIS_FAILED"
CONTRADICTION = "CAUSAL_TIMING_CONTRADICTION"
DEADLINE_FIELD = "221/physics_apply/parent_decision/deadline"
SDK_FIELD = "221/physics_apply/parent_decision/sdk_return"
HEIGHT_FIELD = "222 boundary/post_body/p/2"
BOUNDARY = (222, "boundary")
NEXT = (222, "next_reservation")
STAMPS = ("pre_reserve", "response", "selection", "command", "wrench", "physics_apply")
RECEIPT_FILES = ("events.jsonl", "parent-decisions.jsonl", "ack-seen.jsonl", "channel-receipts.jsonl",
                 "prefix-parent-acks.jsonl", "prefix-child-acks.jsonl")
CASES = ("clean_A", "clean_B", "deadline_plus_one", "sdk_return_plus_one",
         "missing_tail_n", "missing_child_row", "stale_sdk_z")
COPY_CASES = CASES[2:6]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_sealed():
    """Expose only the content-bound prior stage's software interfaces."""
    global S, P
    script = PRIOR / "attempt-3/run.py"
    if digest(script.read_bytes()) != PRIOR_SHA:
        raise ValueError("0008 sealed runner SHA-256 differs")
    spec = importlib.util.spec_from_file_location("sealed_0008", script)
    S = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = S
    spec.loader.exec_module(S)
    P = S.P


def authority(repo, contract, out):
    """Reuse the frozen worker checks with the new preregistered identity."""
    with patch.multiple(S, STAGE=STAGE, KEY=KEY, REG_SHA=REG_SHA, SCRIPT=SCRIPT):
        return S.authority(repo, contract, out)


def provenance(reg, repo, out):
    """Verify parent input seals, then read original native and numerical evidence."""
    sealed = PRIOR / "attempt-3/bundle.json"
    S.equal("0008/bundle_sha256", reg["inputs"][str(sealed)], S.sha(sealed))
    bundle = S.read(sealed)
    parent_seal = S.PREVIOUS / "attempt-3/bundle.json"
    for stage, path, metadata, script_hash in (("0008", sealed, bundle, PRIOR_SHA),
                                             ("0007", parent_seal, S.read(parent_seal), S.PREVIOUS_SHA)):
        expected = dict(ok=True, dir=str(path.parent), candidateCommit=BASE, tree=bundle["tree"],
                        script=script_hash, changed=[], patch=digest(b""))
        S.equal(f"{stage}/bundle", expected, {key: metadata[key] for key in expected})
        S.equal(f"{stage}/patch_sha256", metadata["patch"], S.sha(path.with_name("change.patch")))
    S.equal("sealed/candidate_tree", P.C.git(repo, "rev-parse", "HEAD^{tree}").decode().strip(), bundle["tree"])
    registered = PRIOR / "registration.json"
    S.equal("0008/registration_sha256", S.REG_SHA, S.sha(registered))
    previous = S.read(registered)
    S.equal("0008/inputs", sorted(previous["plan"]["inputs"]), sorted(previous["inputs"]))
    S.equal("0008/input_count", 20, len(previous["inputs"]))
    for name, sha256 in previous["inputs"].items():
        S.equal(f"0008/input/{name}", sha256, S.sha(name))
    S.equal("0008/review", False, S.read(PRIOR / "review.json")["acceptEvidence"])
    for name in ("started.json", "execution.json"):
        S.require(not (PRIOR / name).exists(), f"0008/unexpected {name}")

    archive, source, archive_data, refs, native_prefix, binary = S.provenance(reg, repo, out)
    S.equal("native/scope", ("w64210-i62210-d090", 62210, False),
            (source["scene"], source["table_config"]["initial_state_seed"], source["scoring"]))
    S.equal("native/command_budget", 1000, source["budget"]["command_steps"])

    archived = P.FIVE / "output"
    left, right = (S.read(archived / f"{side}-seal.json")["files"] for side in ("left", "right"))
    common = sorted(set(name for name, _ in S.OP_LOGS.values()) |
                    {"events.jsonl", "replay/prefix.jsonl", "acknowledgments.jsonl", "ack-seen.jsonl"})
    for name in common:
        S.equal(f"0005/shared_prefix/{name}", left[name], right[name])

    numeric = P.SIX / "output"
    index = S.read(P.SIX / "outputs.json")
    S.equal("0006/output_count", 495, len(index))
    replays = {}
    for arm, folder in zip(P.ARMS, ("0006-A-cold", "0006-B-shift"), strict=True):
        raw = (numeric / folder / "45/read.bin").read_bytes()
        S.equal(f"{arm}/replay_framing", P.O.canonical(P.N.parse(raw)) + b"\n", raw)
        replays[arm] = raw
    S.equal("0006/A vs contract response", refs[44]["response"], P.N.parse(replays[P.ARMS[0]]))
    P.save(out / "transitive-inputs.json", dict(
        registration_0008=previous["inputs"], registration_0007=S.read(S.PREVIOUS / "registration.json")["inputs"],
        prior_bundles={"0008": S.sha(sealed), "0007": S.sha(parent_seal)},
        sealed_shared_prefix_files={name: left[name] for name in common},
        numerical_reply_source={arm: dict(path=str(numeric / folder / "45/read.bin"),
                                         bytes=len(replays[arm]), sha256=digest(replays[arm]))
                                for arm, folder in zip(P.ARMS, ("0006-A-cold", "0006-B-shift"), strict=True)},
        numerical_build_manifest_sha256=index["build/build.json"]["sha256"],
        numerical_generated_manifest_sha256=index["build/generated-manifest.json"]["sha256"],
        stage_0006_output_count=len(index), stage_0008_started=0,
    ))
    return archive, source, archive_data, refs, native_prefix, binary, replays


class SoftwareChannel:
    """Capture ACKs read from a local socket pair driven by the original parent gate."""

    def __init__(self, path, stack, dispatch, offer_ref):
        self.parent, self.child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        stack.enter_context(self.parent)
        stack.enter_context(self.child)
        self.wire = stack.enter_context((path / "ack-wire.bin").open("xb"))
        self.receipts = stack.enter_context((path / "channel-receipts.jsonl").open("xb"))
        self.dispatch, self.offer_ref = dispatch, offer_ref
        self.clock = path / "request-clock.json"
        self.scope = dict(arm=path.name, session=uuid.uuid4().hex)
        self.worker = P.N.proc_identity(os.getpid())
        self.index, self.sent = 0, None
        P.save(path / "channel-session.json", dict(**self.scope, worker=self.worker, transport="AF_UNIX/SOCK_STREAM"))

    def settimeout(self, timeout):
        self.parent.settimeout(timeout)
        self.child.settimeout(timeout)

    def sendall(self, byte):
        if byte != b"E":
            self.parent.sendall(byte)
            self.sent = byte
            return
        self.sent = None
        self.child.sendall(byte)
        P.eq(self.parent.recv(1), byte, "fixture offer byte")
        try:
            self.dispatch()
        except (P.C.Finding, P.N.BoundaryError, OSError):
            if self.sent != b"N":
                raise

    def recv(self, size):
        P.eq(size, 1, "fixture ACK width")
        raw = self.child.recv(size)
        P.C.write_bytes(self.wire, raw)
        if raw:
            self.index += 1
            P.C.write_bytes(self.receipts, P.O.canonical(dict(
                **self.scope, index=self.index, byte=raw.decode("ascii"),
                offer=self.offer_ref(), request_clock_sha256=S.sha(self.clock),
            )) + b"\n")
        return raw


def fixture_program(repo, candidate, replays, evidence):
    """Keep the frozen fixture and gate, using saved replies and a byte channel."""
    def compile_fixture(source, filename, mode):
        if filename != f"{P.SCRIPT}:callback_fixtures":
            return compile(source, filename, mode)

        def replace(old, new):
            nonlocal source
            S.equal("fixture/source anchor", 1, source.count(old))
            source = source.replace(old, new, 1)

        # The frozen driver also contains cases outside this registration.
        first = source.index("    for seconds in ")
        following = source.index("    originals = ", first)
        source = source[:first] + source[following:]
        first = source.index("        class Channel:\n")
        following = source.index("        plant, session, approach =", first)
        source = source[:first] + source[following:]
        replace("            channel = Channel()", """            channel = SoftwareChannel(
                path, stack, lambda: gate.handle_offer(decisions), lambda: gate.audit.offer_ref)""")
        replace("    control = [0.2, 0.1, 0., 0.]", "    control = replay_replies[ARMS[1]]['control']")
        replace('''                    if case == "clean_A":
                        return refs[44]["response"]
                    return dict(refs[43]["response"], tick=221, control=control)''',
                "                    return deepcopy(replay_replies[name])")
        # This stage settles from original files. Discard 0008's in-driver assertions.
        first = source.index("            # An unexpected verdict already has a durable disposition")
        following = source.index("    for case in cases:\n", first)
        source = source[:first] + "\n" + source[following:]
        summary = source.rindex('    print(f"封存 220→221')
        source = source[:summary]
        P.durable(evidence, source.encode())
        return compile(source, filename, mode)

    with patch.object(S, "compile", compile_fixture, create=True):
        program = S.fixture_program(repo, candidate)
    program.SoftwareChannel = SoftwareChannel
    program.replay_replies = {arm: P.N.parse(raw) for arm, raw in replays.items()}
    return program


class EvidenceIssue(ValueError):
    """An independently located gap or inconsistency in the original records."""

    def __init__(self, field, expected, observed, *, unavailable=False, **context):
        super().__init__(field)
        self.detail = dict(field=field, expected=expected, observed=observed, **context)
        self.unavailable = unavailable


class Row(NamedTuple):
    record: dict
    location: dict
    raw: bytes


def scan_rows(path, name):
    """Read the complete, parseable prefix and retain the original line count."""
    try:
        with (path / name).open("rb") as stream:
            raw = stream.readlines()
    except OSError as exc:
        return [], dict(rows=None, physical_lines=None, error=str(exc))
    records, error = [], None
    for line, value in enumerate(raw, 1):
        try:
            if not value.endswith(b"\n"):
                raise ValueError("missing line terminator")
            record = P.N.parse(value)
            if not isinstance(record, dict):
                raise ValueError("expected a JSON object")
        except (ValueError, P.N.BoundaryError) as exc:
            error = dict(line=line, sha256=digest(value), message=str(exc))
            break
        records.append(Row(record, dict(path=name, line=line, sha256=digest(value)), value))
    return records, dict(rows=len(records), physical_lines=len(raw), error=error)


def document(path, name):
    rows, summary = scan_rows(path, name)
    if summary["error"] is not None or len(rows) != 1:
        raise EvidenceIssue(name, "one complete JSON record", summary, unavailable=True)
    return rows[0]


def event_key(event):
    return event.get("tick"), event.get("kind")


def event_receipt(event, key):
    expected = P.O.canonical(event.record) + b"\n"
    S.equal("ack/event_encoding", digest(expected), event.location["sha256"])
    return dict(tick=key[0], event=key[1], raw_event_sha256=digest(event.raw[:-1]))


def verify_acks(path, tapes, wire, report):
    """Join archive and live records by ordered event, session and the actual child byte."""
    events, parents, children, channel, arch_parent, arch_child = tapes
    split = len(P.F.KEYS) - 1
    grid = tuple(P.F.KEYS[:-1]) + tuple((221, event) for event in STAMPS) + (BOUNDARY, NEXT)
    for key, event in zip(grid[:split], events[:split]):
        index = event.location["line"] - 1
        S.equal("ack/prefix_event_grid", key, event_key(event.record))
        bound = event_receipt(event, key)
        if index >= min(len(arch_parent), len(arch_child)):
            raise EvidenceIssue("ack/archive_count", [split, split], [len(arch_parent), len(arch_child)],
                                unavailable=True, event=event.location)
        S.equal("ack/archive_parent_prefix", bound, arch_parent[index].record)
        S.equal("ack/archive_child_prefix", dict(byte="Y", **bound), arch_child[index].record)
        report["last_positive"] = dict(byte="Y", **bound)
        report["last_positive_sources"] = dict(event=event.location, parent=arch_parent[index].location,
                                                child=arch_child[index].location)
    if len(events) <= split:
        raise EvidenceIssue("ack/pre_reserve", {"tick": 221, "event": "pre_reserve"}, None, unavailable=True)
    S.equal("ack/archive_count", [split, split], [len(arch_parent), len(arch_child)])
    last = {key: value for key, value in report["last_positive"].items() if key != "byte"}
    session = document(path, "channel-session.json").record
    S.equal("ack/session/arm", path.name, session["arm"])
    S.equal("ack/session/transport", "AF_UNIX/SOCK_STREAM", session["transport"])
    S.equal("ack/session/id", session["session"], uuid.UUID(hex=session["session"]).hex)
    report["channel_session"] = session

    offered = events[split:]
    parents = list(parents)
    rejected = False
    if (path / "first-rejection.json").exists():
        rejection = document(path, "first-rejection.json")
        final = event_receipt(offered[-1], event_key(offered[-1].record))
        S.equal("ack/rejection_event", final, rejection.record["event"])
        S.equal("ack/rejection_byte", "N", rejection.record["byte"])
        if parents and parents[-1].record["event"] == final:
            tentative = parents.pop()
            S.equal("ack/replacement/byte", "Y", tentative.record["byte"])
            S.equal("ack/replacement/last_positive", tentative.record["last_parent_positive"],
                    rejection.record["last_parent_positive"])
            report["superseded_parent_decision"] = dict(source=tentative.location, record=tentative.record)
        parents.append(rejection)
        report["parent_rejection"] = rejection.record
        rejected = True

    expected_count = len(offered)
    report["effective_parent_decision_count"] = len(parents)
    counts = [len(parents), len(children)]
    clock_sha = None
    for index, event in enumerate(offered):
        if split + index >= len(grid):
            raise EvidenceIssue("ack/event_grid", len(grid), len(events))
        key = grid[split + index]
        S.equal("ack/event_grid", key, event_key(event.record))
        bound = event_receipt(event, key)
        if index >= min(counts):
            raise EvidenceIssue("ack/count", [expected_count, expected_count], counts, unavailable=True,
                                sources=["parent-decisions.jsonl", "ack-seen.jsonl"], event=event.location)
        if wire is None or index >= len(wire):
            raise EvidenceIssue("ack/raw_bytes", expected_count, None if wire is None else len(wire),
                                unavailable=True, byte_index=index + 1, source="ack-wire.bin", event=event.location)
        if index >= len(channel):
            raise EvidenceIssue("ack/channel_count", expected_count, len(channel), unavailable=True)
        parent, child, channel_row = parents[index], children[index], channel[index]
        S.equal("ack/parent_event", bound, parent.record["event"])
        S.equal("ack/last_positive", last, parent.record["last_parent_positive"])
        byte = parent.record["byte"]
        S.require(byte in ("Y", "N"), "invalid parent ACK byte")
        if (not rejected and index == expected_count - 1 and byte == "Y"
                and child.record == dict(**bound, byte="N") and wire[index:index + 1] == b"N"):
            raise EvidenceIssue("ack/final_rejection", "durable final N replacing tentative Y", None,
                                unavailable=True, source="first-rejection.json")
        S.equal("ack/child", dict(**bound, byte=byte), child.record)
        S.equal("ack/raw_bytes", byte.encode().hex(), wire[index:index + 1].hex())
        if clock_sha is None:
            clock_sha = channel_row.record["request_clock_sha256"]
        S.equal("ack/channel_receipt", dict(
            arm=path.name, session=session["session"], index=index + 1, byte=byte,
            offer=dict(event.location, line=index + 1), request_clock_sha256=clock_sha,
        ), channel_row.record)
        report["session_request_clock_sha256"] = clock_sha

        sources = dict(event=event.location, parent=parent.location, child=child.location,
                       channel=channel_row.location, wire=dict(path="ack-wire.bin", byte_index=index + 1))
        row = dict(**bound, byte=byte)
        report["ack_ledger"].append(dict(**row, index=index + 1, sources=sources,
                                         last_parent_positive=last,
                                         parent_monotonic_ns=parent.record.get("monotonic_ns")))
        if byte == "Y":
            report["last_positive"], report["last_positive_sources"] = row, sources
            last = bound
        else:
            S.equal("ack/no_follow_on", expected_count, index + 1)

    S.equal("ack/count", [expected_count, expected_count], counts)
    S.equal("ack/raw_bytes", expected_count, len(wire))
    S.equal("ack/channel_count", expected_count, len(channel))
    for name, summary in report["receipt_line_counts"].items():
        if summary["error"] is not None:
            raise EvidenceIssue("ack/incomplete_record", name, summary["error"], unavailable=True)


def require_ns(field, value):
    """Reject booleans and rounded or string representations of nanoseconds."""
    if type(value) is not int or value < 0:
        raise EvidenceIssue(field, "nonnegative integer nanoseconds", value, unavailable=value is None)
    return value


def check_timing(path, events, report):
    """Bind permitted effects to the 221 request and evaluate every observed clock edge."""
    timing = report["timing"]
    granted = {(ack["tick"], ack["event"]): ack for ack in report["ack_ledger"] if ack["byte"] == "Y"}
    if (221, "pre_reserve") not in granted:
        return None

    request = document(path, "request-clock.json")
    S.equal("request-clock/channel_sha256", report["session_request_clock_sha256"], request.location["sha256"])
    start = require_ns("request-clock/start_ns", request.record.get("start_ns"))
    deadline = require_ns("request-clock/deadline_ns", request.record.get("deadline_ns"))
    timing.update(clock="CLOCK_MONOTONIC", start_ns=start, deadline_ns=deadline, clock_source=request.location)
    request_ack = granted[221, "pre_reserve"]
    pending = events[request_ack["sources"]["event"]["line"] - 1]
    previous = events[pending.location["line"] - 2]
    wire = pending.record["science"]["wire"].encode("utf-8")
    S.equal("request/frozen_bytes", (908, WIRE_SHA), (len(wire), digest(wire)))
    P.bind_final_request(pending.record, previous.record, wire)
    timing["request"] = dict(bytes=len(wire), sha256=digest(wire), event=pending.location,
                             raw_event_sha256=request_ack["raw_event_sha256"])
    if (221, "response") in granted:
        sent = (path / "requests-wire.jsonl").read_bytes().splitlines(keepends=True)
        if len(sent) < 45:
            raise EvidenceIssue("request/wire_count", 45, len(sent), unavailable=True)
        S.equal("request/wire_count", 45, len(sent))
        S.equal("request/sent_sha256", WIRE_SHA, digest(sent[-1]))
        timing["request"]["sent"] = dict(path="requests-wire.jsonl", line=45, sha256=digest(sent[-1]))

    def point(source, field, value):
        ns = require_ns(f"{source['path']}/{field}", value)
        return dict(ns=ns, remaining_to_request_deadline_ns=deadline - ns,
                    source=dict(source, field=field))

    lo = point(request.location, "start_ns", start)
    hi = point(request.location, "deadline_ns", deadline)

    def file_point(row, field):
        return point(row.location, field, row.record.get(field))

    def edge(field, lhs, op, rhs):
        relation = {"<": operator.lt, "<=": operator.le, "==": operator.eq}[op]
        timing["edges"].append(dict(field=field, left=lhs, operator=op, right=rhs,
                                    satisfied=relation(lhs["ns"], rhs["ns"])))

    def event(record):
        return events[record["sources"]["event"]["line"] - 1].record

    span = dict(hi, ns=start + NANOSECOND_WINDOW, remaining_to_request_deadline_ns=deadline - start - NANOSECOND_WINDOW,
                source=dict(request.location, field="start_ns + 1000000000"))
    edge("request-clock/deadline_span", span, "==", hi)
    positive = {}
    for name in STAMPS:
        if (221, name) in granted:
            ack = granted[221, name]
            stamp = point(ack["sources"]["parent"], "monotonic_ns", ack["parent_monotonic_ns"])
            positive[name] = stamp
            edge(f"221/{name}/parent_decision/start", lo, "<=", stamp)
            edge(f"221/{name}/parent_decision/deadline", stamp, "<", hi)
    timing["all_221_y_inside_request"] = all(edge["satisfied"] for edge in timing["edges"])
    ordered = list(positive.items())
    for (first, lhs), (second, rhs) in zip(ordered, ordered[1:]):
        edge(f"221/{first}/before/{second}", lhs, "<=", rhs)

    permit = document(path, "permit.json")
    worker = report["channel_session"]["worker"]
    permit_values = dict(arm=path.name, pid=worker["pid"], start_ticks=worker["start_ticks"],
                         tick=221, sequence=45, wire_sha256=digest(wire), wire=wire.decode("utf-8"))
    for name, val in permit_values.items():
        S.equal(f"request/permit/{name}", val, permit.record[name])
    edge("permit.json/start_binding", file_point(permit, "start_ns"), "==", lo)
    edge("permit.json/deadline_binding", file_point(permit, "deadline_ns"), "==", hi)
    prior = permit
    for name, file, key, link in (
        ("selection", "command-permit.json", "selection", "permit_sha256"),
        ("command", "apply-permit.json", "command", "selection_sha256"),
        ("wrench", "wrench-permit.json", "wrench", "apply_sha256"),
        ("physics_apply", "sdk-permit.json", "wrench", "prior_permit_sha256"),
    ):
        if name not in positive:
            continue
        permit = document(path, file)
        S.equal(f"{file}/{key}", event(granted[221, name])["science"], permit.record[key])
        S.equal(f"{file}/{link}", prior.location["sha256"], permit.record[link])
        edge(f"{file}/deadline_binding", file_point(permit, "deadline_ns"), "==", hi)
        if name == "selection":
            S.equal(f"{file}/solver", worker["start_ticks"], permit.record["solver"])
        prior = permit

    if "physics_apply" in positive:
        composer = document(path, "composer-return.json")
        sdk = document(path, "sdk-write-return.json")
        pre, post = (document(path, f"physics-{phase}.json") for phase in ("pre", "post"))
        S.equal("physics/step", [224, 224], [pre.record["step"], post.record["step"]])
        composed = file_point(composer, "monotonic_ns")
        returned = file_point(sdk, "monotonic_ns")
        entered = file_point(pre, "entered_ns")
        reserved = file_point(pre, "reserved_ns")
        completed = file_point(post, "completed_ns")
        edge("224/request_deadline_binding", file_point(pre, "deadline_ns"), "==", hi)
        edge("224/sdk_return_binding", file_point(pre, "sdk_return_ns"), "==", returned)
        edge("221/wrench/parent_decision/composer_return", positive["wrench"], "<=", composed)
        edge("221/composer_return/physics_apply_decision", composed, "<=", positive["physics_apply"])
        edge(SDK_FIELD, positive["physics_apply"], "<=", returned)
        edge("224/sdk_return/entered", returned, "<=", entered)
        edge("224/entered/reserved", entered, "<=", reserved)
        edge("224/reserved/deadline", reserved, "<", hi)
        edge("224/reserved/completed", reserved, "<=", completed)
        if BOUNDARY in granted:
            ack = granted[BOUNDARY]
            boundary = point(ack["sources"]["parent"], "monotonic_ns", ack["parent_monotonic_ns"])
            edge("222/physics_completed/boundary_decision", completed, "<=", boundary)

    first = next((edge for edge in timing["edges"] if not edge["satisfied"]), None)
    if first is not None:
        lhs, rhs = first["left"], first["right"]
        return EvidenceIssue(first["field"], dict(operator=first["operator"], reference_ns=rhs["ns"]),
                             lhs["ns"], timing_edge=True, deadline_ns=deadline, overrun_ns=lhs["ns"] - rhs["ns"],
                             reference_ns=rhs["ns"], left=lhs, right=rhs)
    return None


def issue_detail(exc):
    """Keep the original mismatch values in a JSON-compatible error record."""
    def encode(value):
        if isinstance(value, bytes):
            return dict(bytes=len(value), hex=value.hex())
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return repr(value)
        return value

    return encode(getattr(exc, "detail", getattr(exc, "difference",
                                                  dict(field=type(exc).__name__, observed=str(exc)))))


def read_operations(path, report):
    """Keep prefix counts when an operation tape has a missing or torn suffix."""
    logs = {}
    for name, _ in S.OP_LOGS.values():
        if name in logs:
            continue
        rows, summary = scan_rows(path, name)
        logs[name] = rows
        report["operation_line_counts"][name] = summary
        if summary["error"] is not None:
            report["ledger_gaps"][name] = summary["error"]
    for field, (name, phase) in S.OP_LOGS.items():
        count = sum(phase is None or row.record.get("event", row.record.get("phase")) == phase
                    for row in logs[name])
        report["counts"][field] = None if name in report["ledger_gaps"] else count
        if report["operation_line_counts"][name]["rows"] is not None:
            report["readable_operation_counts"][field] = count

    commands = logs["commands.jsonl"]
    if report["operation_line_counts"]["commands.jsonl"]["rows"] is not None:
        known = sum(row.record.get("event") == "reserve" and row.record.get("tick") == 222
                    for row in commands)
        report["readable_next_command_reservations"] = known
        if "commands.jsonl" not in report["ledger_gaps"]:
            report["next_command_reservations"] = known
    return logs


def read_arm(path, report):
    """Record what is readable before checking verdicts or terminal predicates."""
    tapes = []
    for name in RECEIPT_FILES:
        tape, summary = scan_rows(path, name)
        tapes.append(tape)
        report["receipt_line_counts"][name] = summary
    events = tapes[0]
    event_summary = report["receipt_line_counts"]["events.jsonl"]
    if event_summary["rows"] is not None:
        report["next_reservation_offers"] = sum(event_key(row.record) == NEXT for row in events)
    report["next_reservation_offer_count_complete"] = event_summary["error"] is None

    try:
        wire = (path / "ack-wire.bin").read_bytes()
    except OSError as exc:
        report["raw_ack_read_error"] = str(exc)
        wire = None
    if wire is not None:
        report.update(raw_ack_bytes=wire.decode("ascii", "backslashreplace"),
                      raw_ack_bytes_hex=wire.hex(), raw_ack_length=len(wire), raw_ack_sha256=digest(wire))
        for byte_index, row in enumerate(events[len(P.F.KEYS) - 1:]):
            field = {BOUNDARY: "boundary", NEXT: "next_reservation"}.get(event_key(row.record))
            if field is not None and byte_index < len(wire):
                report[f"raw_{field}_ack"] = wire[byte_index:byte_index + 1].decode("ascii", "backslashreplace")
                report[f"raw_{field}_ack_source"] = dict(event=row.location, wire_byte_index=byte_index + 1)

    operations = read_operations(path, report)
    if events and event_key(events[0].record) == (0, "boundary"):
        try:
            epoch, = events[0].record["science"]["state"]["driver_clock"]
        except (KeyError, TypeError, ValueError):
            epoch = None
        if type(epoch) in (int, float) and math.isfinite(epoch):
            report["task_deadline"] = dict(clock="simulation", reset_epoch_s=epoch, duration_s=10.0,
                                           deadline_s=epoch + 10.0, reset_source=events[0].location)

    stop, stop_summary = scan_rows(path, "worker-stop.json")
    if len(stop) == 1 and stop_summary["error"] is None:
        report["worker_stop"] = stop[0].record
        stop_record = stop[0].record.get("stop")
        if isinstance(stop_record, dict):
            report["worker_status"] = stop_record.get("status")

    replies = operations["responses-wire.jsonl"]
    if len(replies) >= 45:
        response = replies[44]
        report["raw_reply_221"] = dict(source=response.location, reply=response.record)
    return tapes, wire


def read_receipt_checks(path, tapes, wire, report):
    """Preserve the verified prefix and clock evidence even if the tail is missing."""
    source_errors = (OSError, ValueError, TypeError, KeyError, IndexError, P.N.BoundaryError, P.C.Finding)
    ack_issue = timing_issue = None
    try:
        verify_acks(path, tapes, wire, report)
        report["receipt_chain_complete"] = True
    except source_errors as exc:
        ack_issue = exc
    for ack in report["ack_ledger"]:
        key = (ack["tick"], ack["event"])
        if key == BOUNDARY:
            report["verified_boundary_ack"] = ack["byte"]
        if key == NEXT:
            report["verified_next_reservation_ack"] = ack["byte"]
    try:
        timing_issue = check_timing(path, tapes[0], report)
    except source_errors as exc:
        timing_issue = exc
    report["receipt_issue"] = issue_detail(ack_issue) if ack_issue else None
    report["timing_issue"] = issue_detail(timing_issue) if timing_issue else None
    return ack_issue, timing_issue


def empty_settlement(path):
    return dict(arm=path.name, outcome=INCOMPLETE, evidence_unavailable=True,
                accepted_222_completions=0, raw_ack_bytes=None, raw_ack_bytes_hex=None, raw_ack_length=None,
                raw_boundary_ack=None, raw_next_reservation_ack=None, verified_boundary_ack=None,
                verified_next_reservation_ack=None, ack_ledger=[], last_positive=None,
                receipt_chain_complete=False, receipt_line_counts={}, counts={}, ledger_gaps={},
                operation_line_counts={}, readable_operation_counts={}, readable_next_command_reservations=None,
                next_reservation_offers=None, next_reservation_offer_count_complete=False,
                next_command_reservations=None, next_reservations_executed=None, first_difference=None,
                worker_status=None, task_deadline=None, timing=dict(edges=[], all_221_y_inside_request=None))


def missing_evidence(exc):
    """Keep unreadable files and unidentified fields out of the contradiction class."""
    return (isinstance(exc, (OSError, json.JSONDecodeError, KeyError, IndexError))
            or getattr(exc, "unavailable", False))


def settle_disk(path, binary, validator, replay, report):
    """Apply causal receipt checks and reuse the sealed endpoint disk settlement."""
    tapes, wire = read_arm(path, report)
    ack_issue, timing_issue = read_receipt_checks(path, tapes, wire, report)
    if ack_issue:
        report["first_difference"] = issue_detail(ack_issue)
        report["evidence_unavailable"] = missing_evidence(ack_issue)
        if not report["evidence_unavailable"]:
            report["outcome"] = FAILED
        return
    prior = S.settle_disk(path, binary, witness_source=SOURCE, validator=validator)
    report["endpoint_check"] = dict(outcome=prior["outcome"], difference=prior.get("first_difference"),
                                    error=prior.get("evidence_error"),
                                    evidence_unavailable=prior.get("evidence_unavailable"))
    if "solver_221" in prior:
        report["solver_221"] = prior["solver_221"]
    validated = prior["outcome"] in ("CONTROL_REPRODUCED", "FIRST_NATIVE_COMMAND_COMPLETED")

    reply = report.get("raw_reply_221")
    if reply and reply["source"]["sha256"] != digest(replay):
        report.update(outcome=FAILED, evidence_unavailable=False, first_difference=dict(
            field="221/recorded_response_sha256", expected=digest(replay),
            observed=reply["source"]["sha256"], source=reply["source"]))
        return
    if timing_issue:
        report["first_difference"] = issue_detail(timing_issue)
        if validated and not missing_evidence(timing_issue):
            verdict = CONTRADICTION if report["first_difference"].get("timing_edge") else FAILED
            report.update(outcome=verdict, evidence_unavailable=False,
                          next_reservations_executed=prior["next_reservations_executed"])
        return
    if validated:
        report.update(outcome=prior["outcome"], evidence_unavailable=False,
                      accepted_222_completions=prior["accepted_222_completions"],
                      next_reservations_executed=prior["next_reservations_executed"])
        return

    report["first_difference"] = prior.get("first_difference") or prior.get("evidence_error")
    if prior.get("first_difference") and report["verified_boundary_ack"] == "Y":
        # Endpoint checking can return early. Verify the rest of the original evidence with
        # the frozen acceptance criterion before attributing a complete erroneous release.
        frozen = S.frozen_settlement(path, binary, validator=validator)
        report["frozen_endpoint_check"] = dict(outcome=frozen["outcome"], error=frozen.get("evidence_error"))
        if frozen["outcome"] == "FIRST_NATIVE_COMMAND_COMPLETED":
            report.update(outcome=FAILED, evidence_unavailable=False,
                          next_reservations_executed=frozen["next_reservations_executed"])
    elif "parent_rejection" in report:
        rejection = report["parent_rejection"]["detail"]
        report["first_difference"] = report["first_difference"] or rejection
        field = rejection.get("field", "")
        if (not report["ledger_gaps"] and not prior.get("evidence_unavailable")
                and not field.endswith("/missing")):
            report.update(outcome=FAILED, evidence_unavailable=False)
    if report["first_difference"] is None:
        report["first_difference"] = dict(field="settlement/operation_evidence", observed=report["ledger_gaps"],
                                          response_available=reply is not None,
                                          stop_available="worker_stop" in report)


def raw_manifest(path):
    """Inventory the entire arm tree before deriving any settlement report in it."""
    files, directories = {}, []
    for item in sorted(path.rglob("*")):
        rel = item.relative_to(path).as_posix()
        S.require(not item.is_symlink(), f"unexpected raw symlink {rel}")
        if item.is_dir():
            directories.append(rel)
        else:
            S.require(item.is_file(), f"unexpected raw artifact {rel}")
            files[rel] = dict(bytes=item.stat().st_size, sha256=S.sha(item))
    return dict(files=files, directories=directories)


def clone_with_change(base, clone, baseline, name, original, changed):
    """Copy the complete tree and prove a single-file, byte-local substitution."""
    S.equal("copy/source_sha256", baseline["files"][name]["sha256"], digest(original))
    S.require(original != changed, f"copy did not change {name}")
    shutil.copytree(base, clone)
    S.equal("copy/pre_edit_manifest", baseline, raw_manifest(clone))
    with (clone / name).open("wb") as stream:
        P.C.write_bytes(stream, changed)
    observed = raw_manifest(clone)
    expected = dict(baseline, files=dict(baseline["files"], **{
        name: dict(bytes=len(changed), sha256=digest(changed)),
    }))
    S.equal("copy/post_edit_manifest", expected, observed)
    return dict(base_path=str(base), copy_path=str(clone), changed_file=name,
                original_file=baseline["files"][name], modified_file=observed["files"][name],
                unchanged_file_count=len(observed["files"]) - 1, full_tree=observed)


def make_copy(name, base, clone, baseline, clean):
    """Construct one of the four registered modifications from this run's clean B."""
    if name in ("deadline_plus_one", "sdk_return_plus_one"):
        file = "parent-decisions.jsonl"
        before = (base / file).read_bytes()
        lines = before.splitlines(keepends=True)
        physics, = [row for row in clean["ack_ledger"] if (row["tick"], row["event"], row["byte"])
                    == (221, "physics_apply", "Y")]
        line = physics["sources"]["parent"]["line"]
        original = P.N.parse(lines[line - 1])
        S.equal("copy/parent_line", P.O.canonical(original) + b"\n", lines[line - 1])
        deadline = clean["timing"]["deadline_ns"]
        sdk = document(base, "sdk-write-return.json")
        returned = require_ns("copy/sdk_return", sdk.record["monotonic_ns"])
        value = deadline + 1 if name == "deadline_plus_one" else returned + 1
        if name == "sdk_return_plus_one" and value >= deadline:
            raise EvidenceIssue("copy/sdk_return_gap", {"monotonic_ns_lt": deadline}, value,
                                unavailable=True, sdk_source=sdk.location, sdk_return_ns=returned)
        replaced = dict(original, monotonic_ns=value)
        lines[line - 1] = P.O.canonical(replaced) + b"\n"
        after = b"".join(lines)
        detail = dict(line=line, old_monotonic_ns=original["monotonic_ns"], new_monotonic_ns=value,
                      deadline_ns=deadline, sdk_return_ns=returned, sdk_source=sdk.location)
    elif name == "missing_tail_n":
        file = "ack-wire.bin"
        before = (base / file).read_bytes()
        S.equal("copy/final_byte", b"N", before[-1:])
        after = before[:-1]
        detail = dict(removed_bytes=1, last_byte_hex=before[-1:].hex())
    else:
        file = "ack-seen.jsonl"
        before = (base / file).read_bytes()
        last = before.splitlines(keepends=True)[-1]
        S.require(last.endswith(b"\n"), "copy requires a complete child record")
        S.equal("copy/child_final_verdict", "N", P.N.parse(last)["byte"])
        after = before[:-len(last)]
        detail = dict(removed_bytes=len(last), removed_line_sha256=digest(last))
    proof = clone_with_change(base, clone, baseline, file, before, after)
    return dict(proof, edit=detail)


def prove_stale(clean, stale, binary):
    """Verify the independently regenerated endpoint change and unchanged packets."""
    left, right = [S.chain_rows(path / "replay/prefix.jsonl", binary) for path in (clean, stale)]
    S.equal("stale/chain_lengths", [223, 223], [len(left), len(right)])
    S.equal("stale/preceding_chain", left[:-1], right[:-1])
    source_z = left[220]["state"]["raw"]["body_pose_xyzw"][0][2]
    old_z = left[-1]["state"]["raw"]["body_pose_xyzw"][0][2]
    S.equal("stale/state_delta", [dict(field="/raw/body_pose_xyzw/0/2", clean=old_z, stale=source_z)],
            S.value_differences(left[-1]["state"], right[-1]["state"]))
    left_events, right_events = [list(S.rows(path / "events.jsonl")) for path in (clean, stale)]
    pos = next(i for i, row in enumerate(left_events) if event_key(row) == BOUNDARY)
    S.equal("stale/unchanged_other_events", left_events[:pos] + left_events[pos + 1:],
            right_events[:pos] + right_events[pos + 1:])
    S.equal("stale/event_delta", [dict(field="/science/state/raw/body_pose_xyzw/0/2", clean=old_z, stale=source_z)],
            S.value_differences(left_events[pos], right_events[pos]))
    shared = {}
    for file in ("arrived_packets.jsonl", "requests-wire.jsonl", "responses-wire.jsonl"):
        shared[file] = S.sha(clean / file)
        S.equal(f"stale/shared/{file}", shared[file], S.sha(stale / file))
    witness = S.validate_witness(stale, right[-1], SOURCE)
    S.equal("stale/witness_z", source_z, witness["tensors"]["body_pose_xyzw"]["value"][0][2])
    sessions = [document(path, "channel-session.json").record["session"] for path in (clean, stale)]
    S.require(sessions[0] != sessions[1], "stale fixture reused the clean channel session")
    return dict(source_tick=220, source_prefix=left[220]["receipt"], clean_prefix=left[-1]["receipt"],
                stale_prefix=right[-1]["receipt"], clean_height_m=old_z, stale_height_m=source_z,
                boundary_event_line=pos + 1, shared_original_sha256=shared, independent_sessions=sessions)


def expectations():
    """Freeze the seven result predicates without supplying observations."""
    a, b = (S.expected_fixture(name, True)["counts"] for name in CASES[:2])
    clean_a = dict(outcome="CONTROL_REPRODUCED", worker_status="INVALID_NATIVE_RESULT",
                   raw_ack_bytes="YY", raw_ack_length=2, live_counts=[2, 2, 2],
                   raw_boundary_ack=None, verified_boundary_ack=None, next_reservation_offers=0,
                   raw_next_reservation_ack=None, verified_next_reservation_ack=None,
                   next_command_reservations=0, next_reservations_executed=0, accepted_222_completions=0,
                   counts=a, evidence_unavailable=False, first_difference=None, ack_chain=True,
                   raw_reply_221=dict(reply=dict(raw_status=4, control=None)), inside_deadline=True,
                   task_deadline=dict(clock="simulation", reset_epoch_s=0., duration_s=10., deadline_s=10.),
                   last_positive=dict(tick=221, event="response", byte="Y"))
    clean_b = dict(clean_a, outcome="FIRST_NATIVE_COMMAND_COMPLETED", worker_status="GATED_STOP",
                   raw_ack_bytes="YYYYYYYN", raw_ack_length=8, live_counts=[8, 8, 8],
                   raw_boundary_ack="Y", verified_boundary_ack="Y", next_reservation_offers=1,
                   raw_next_reservation_ack="N", verified_next_reservation_ack="N", counts=b,
                   accepted_222_completions=1, raw_reply_221=dict(reply=dict(raw_status=0)),
                   last_positive=dict(tick=222, event="boundary", byte="Y"))
    contradicted = dict(clean_b, outcome=CONTRADICTION, accepted_222_completions=0)
    incomplete = dict(clean_b, outcome=INCOMPLETE, accepted_222_completions=0, ack_chain=False,
                      evidence_unavailable=True, next_reservations_executed=None, verified_next_reservation_ack=None)
    return dict(
        clean_A=clean_a, clean_B=clean_b,
        deadline_plus_one=dict(contradicted, first_difference=dict(field=DEADLINE_FIELD, overrun_ns=1),
                               inside_deadline=False),
        sdk_return_plus_one=dict(contradicted, first_difference=dict(field=SDK_FIELD, overrun_ns=1)),
        missing_tail_n=dict(incomplete, raw_ack_bytes="YYYYYYY", raw_ack_length=7, raw_next_reservation_ack=None,
                            first_difference=dict(field="ack/raw_bytes")),
        missing_child_row=dict(incomplete, live_counts=[8, 8, 7], first_difference=dict(field="ack/count")),
        stale_sdk_z=dict(clean_b, outcome=FAILED, accepted_222_completions=0,
                         first_difference=dict(field=HEIGHT_FIELD, expected=0.7452932000160217,
                                               observed=0.7490101456642151)),
    )


def compare(expected, observed, prefix=""):
    """Compare only preregistered fields and retain each observed deviation."""
    if isinstance(expected, dict) and isinstance(observed, dict):
        return [difference for name, value in expected.items()
                for difference in compare(value, observed.get(name), f"{prefix}/{name}")]
    return [] if expected == observed else [dict(field=prefix, expected=expected, observed=observed)]


def record_case(entry, report, expected, filename):
    """Publish the lower-level verdict separately from the expectation assessment."""
    report["ack_chain"] = report["receipt_chain_complete"]
    report["inside_deadline"] = report["timing"]["all_221_y_inside_request"]
    lines = report["receipt_line_counts"]
    report["live_counts"] = [lines.get(name, {}).get("rows") for name in (
        "events.jsonl", "parent-decisions.jsonl", "ack-seen.jsonl")]
    if report["live_counts"][0] is not None:
        report["live_counts"][0] = max(0, report["live_counts"][0] - (len(P.F.KEYS) - 1))
    P.save(filename, report)
    mismatches = compare(expected, report)
    keys = (*expected.keys(), "receipt_line_counts", "operation_line_counts", "readable_operation_counts",
            "readable_next_command_reservations", "last_positive_sources", "raw_ack_bytes_hex",
            "raw_boundary_ack_source", "raw_next_reservation_ack_source", "solver_221",
            "next_reservation_offer_count_complete")
    entry.update(disposition=report["outcome"], evidence_unavailable=report["evidence_unavailable"],
                 expectation_met=not mismatches and "construction_error" not in entry,
                 mismatches=mismatches, settlement=str(filename),
                 observed={key: report.get(key) for key in keys})


class StageDeadline(RuntimeError):
    """Leave time for the worker to report the unfinished denominator."""


def only_software(event, arguments):
    """Permit local receipt channels and exclude native runtime and backend entry points."""
    S.only_software(event, arguments)
    if event in ("ctypes.dlopen", "socket.bind", "socket.getaddrinfo") or (
            event == "socket.__new__" and arguments[1:3] != (socket.AF_UNIX, socket.SOCK_STREAM)):
        raise RuntimeError(f"software-only runtime denied: {event}")


def run_suite(out, repo, source, archive_data, refs, binary, replays, result):
    """Rebuild the three channel sessions and assess the seven registered cases."""
    raw_root, evidence = out / "raw", out / "settlement"
    raw_root.mkdir()
    evidence.mkdir()
    plan = expectations()
    P.save(out / "case-expectations.json", plan)
    prefix = S.chain_rows(P.FIVE / "output/left/replay/prefix.jsonl", binary)
    prefix_counts = {arm: S.observed_operations(P.FIVE / "output" / side)[1]
                     for arm, side in zip(P.ARMS, ("left", "right"), strict=True)}
    result["archive_prefix_operation_counts"] = prefix_counts
    P.O.source_paths(repo)
    production = P.F.production_sources(repo)
    profile = P.C.load_model(source)
    validator = SimpleNamespace(validate_control=production.validate_control, profile=profile,
                                bounds=P.C.limits(profile)[1])
    programs = {candidate: fixture_program(
        repo, candidate, replays, evidence / ("candidate-fixture.py" if candidate else "frozen-fixture.py"))
                for candidate in (True, False)}

    cases = result["cases"]
    arms = {name: raw_root / name / P.ARMS[name != "clean_A"] for name in CASES}
    settlements = {}

    def settle(name):
        path = arms[name]
        report = empty_settlement(path)
        cases[name]["settlement_started"] = True
        try:
            settle_disk(path, binary, validator, replays[path.name], report)
        except Exception as exc:
            report.update(outcome=INCOMPLETE, evidence_unavailable=True, accepted_222_completions=0,
                          program_error=issue_detail(exc))
            report["first_difference"] = report["first_difference"] or issue_detail(exc)
            raise
        finally:
            record_case(cases[name], report, plan[name], evidence / f"{name}.json")
        cases[name]["settlement_completed"] = True
        settlements[name] = report

    def construction_failed(name, exc):
        path, entry = arms[name], cases[name]
        detail = issue_detail(exc)
        entry["construction_error"] = detail
        report = empty_settlement(path)
        if path.is_dir():
            try:
                tapes, wire = read_arm(path, report)
                read_receipt_checks(path, tapes, wire, report)
                P.save(evidence / f"{name}-partial-manifest.json", raw_manifest(path))
            except Exception as capture_error:
                report["retention_error"] = issue_detail(capture_error)
        report["first_difference"] = report.get("receipt_issue") or report.get("timing_issue") or detail
        record_case(entry, report, plan[name], evidence / f"{name}.json")

    def generate(name, candidate):
        case, path = cases[name], arms[name]
        case.update(started=True, channel_fixture=True, raw_path=str(path))
        program = programs[candidate]
        program.selected_cases, program.prefix_rows = (name,), prefix
        try:
            program.callback_fixtures(raw_root, repo, archive_data, refs, source)
            case["channel_fixture_returned"] = True
            manifest = evidence / f"{name}-manifest.json"
            P.save(manifest, raw_manifest(path))
            case["raw_manifest"] = str(manifest)
        except Exception as exc:
            construction_failed(name, exc)
            raise
        settle(name)

    generate("clean_A", True)
    generate("clean_B", True)
    clean_path = arms["clean_B"]
    clean_b = settlements["clean_B"]
    if (clean_b["receipt_chain_complete"] and clean_b["timing_issue"] is None
            and clean_b["verified_boundary_ack"] == "Y" and clean_b["verified_next_reservation_ack"] == "N"):
        baseline = S.read(Path(cases["clean_B"]["raw_manifest"]))
        for name in COPY_CASES:
            case = cases[name]
            case.update(started=True, raw_path=str(arms[name]))
            try:
                proof = make_copy(name, clean_path, arms[name], baseline, clean_b)
                manifest = evidence / f"{name}-copy.json"
                P.save(manifest, proof)
                case["copy_proof"] = str(manifest)
            except Exception as exc:
                construction_failed(name, exc)
                if not isinstance(exc, EvidenceIssue) or not exc.unavailable:
                    raise
                continue
            settle(name)
    else:
        for name in COPY_CASES:
            cases[name]["not_run_reason"] = "clean_B lacks complete source receipts for a controlled copy"
    generate("stale_sdk_z", False)
    case = cases["stale_sdk_z"]
    if settlements["stale_sdk_z"]["raw_boundary_ack"] is None or clean_b["raw_boundary_ack"] is None:
        case["expectation_met"] = False
        case["isolation_unavailable"] = True
        return
    try:
        proof = prove_stale(clean_path, arms["stale_sdk_z"], binary)
        P.save(evidence / "stale_sdk_z-comparison.json", proof)
    except Exception as exc:
        case["expectation_met"] = False
        case["isolation_error"] = issue_detail(exc)
        raise
    result["stale_isolation_verified"] = True


def main():
    begin = time.monotonic()
    out = Path(os.environ["RL_OUT"])
    if out != STAGE / "output" or out.resolve(strict=True) != out or not out.is_dir():
        raise ValueError("RL_OUT is outside the registered stage output")
    cases = {name: dict(started=False, channel_fixture=False, channel_fixture_returned=False,
                        settlement_started=False, settlement_completed=False,
                        disposition="NOT_RUN", expectation_met=False, evidence_unavailable=None) for name in CASES}
    result = dict(experiment_key=KEY, goal=GOAL, stage=STAGE.name, outcome="EXECUTION_ERROR", cases=cases,
                  episodes=0, updates=0, scored_episodes=0, legal_pairs=0, wait_value_samples=0,
                  commit_legal=None, wait_legal=None, isaac_launches=0, real_sdk_samples=0,
                  real_resets=0, physical_steps=0, backend_reservations=0, backend_solves=0,
                  commands_applied=0, training_updates=0, stale_isolation_verified=False,
                  wall_limit_s=120, runner_stop_s=117,
                  scope=dict(controller="089", wave="w64210", initialization="i62210", direction="d090",
                             reset_seed=62210, witness_source=SOURCE, endpoint_counts_scope="software_fixture",
                             interval_tolerance_s=1e-12,
                             episode_deadline_from_reset_s=10.0, sdk_motion_interval_s=.01))

    def timeout(_signal, _frame):
        raise StageDeadline("registered 120 s software window")

    signal.signal(signal.SIGALRM, timeout)
    signal.signal(signal.SIGTERM, timeout)
    signal.setitimer(signal.ITIMER_REAL, result["runner_stop_s"])
    rc = 1
    try:
        load_sealed()
        repo = Path(os.environ["RL_REPO"]).resolve(strict=True)
        contract = Path(os.environ["RL_CONTRACT"]).resolve(strict=True)
        reg, identity = authority(repo, contract, out)
        P.save(out / "run-identity.json", identity)
        archive, source, archive_data, refs, native_prefix, binary, replays = provenance(reg, repo, out)
        sys.addaudithook(only_software)
        result["historical_task"] = dict(model="Otter 089", scene=source["scene"], seed=62210,
                                        wave_seed=64210, direction_deg=90, task_deadline_s=10.0,
                                        task_deadline_clock="simulation reset epoch",
                                        native_stop=S.read(archive / "completion.json"))
        S.archived_intervals(out, archive, source, binary, native_prefix, result)
        S.equal("historical/accepted_intervals", 221, result["historical_intervals_passed"])
        run_suite(out, repo, source, archive_data, refs, binary, replays, result)
        gaps = [case for case in cases.values() if case["evidence_unavailable"] and not case["expectation_met"]]
        if all(case["expectation_met"] for case in cases.values()) and result["stale_isolation_verified"]:
            result["outcome"], rc = "SOFTWARE_CAUSAL_RECEIPTS_VERIFIED", 0
        elif gaps:
            result["outcome"] = INCOMPLETE
            if all(case.get("construction_error", {}).get("field") == "copy/sdk_return_gap" for case in gaps):
                rc = 0
        else:
            result["outcome"], rc = FAILED, 0
    except Exception as exc:
        result["error"] = issue_detail(exc)
        if isinstance(exc, (StageDeadline, EvidenceIssue)) or any(case["started"] for case in cases.values()):
            result["outcome"] = INCOMPLETE
        traceback.print_exc()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    statuses = Counter(case["disposition"] for case in cases.values())
    settled = sum(case["settlement_completed"] for case in cases.values())
    result["fixture_denominators"] = dict(
        planned=len(CASES), started=sum(case["started"] for case in cases.values()), not_run=statuses["NOT_RUN"],
        actual_channel_fixtures=sum(case["channel_fixture"] for case in cases.values()),
        channel_fixtures_returned=sum(case["channel_fixture_returned"] for case in cases.values()),
        settled=settled, unsettled=len(CASES) - settled,
        expectations_met=sum(case["expectation_met"] for case in cases.values()), dispositions=dict(statuses),
        evidence_unavailable=sum(case["evidence_unavailable"] is True for case in cases.values()),
        accepted_fixture_222_completions=sum(case.get("observed", {}).get("accepted_222_completions", 0)
                                             for case in cases.values()))
    result.update(elapsed_s=time.monotonic() - begin, runner_exit=rc)
    # Publish the error receipt even if the sealed runner could not be imported.
    with (out / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    print(f"{KEY} {result['outcome']}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
