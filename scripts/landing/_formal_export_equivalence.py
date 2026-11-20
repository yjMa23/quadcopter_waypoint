"""Prove the formal export correction leaves the frozen evaluation path equivalent."""

import ast
from hashlib import sha256
import io
from pathlib import Path
import re
import subprocess


_ENTRY = "scripts/landing/cold_start_recovery_v1.py"
_RUNNER = "source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/runner.py"
_ALLOWED_ADDITIONS = {
    "scripts/landing/_formal_export_equivalence.py",
    "scripts/landing/_formal_export_recovery.py",
    "tests/landing_v2/test_formal_export_config.py",
    "tests/landing_v2/test_formal_export_recovery.py",
}
_SOURCE_PATHS = (
    "source", "configs", "scripts/landing", "scripts/rl_games",
    "benchmarks/sea_state/profiles.yaml", "tests/landing_v2",
    "tests/test_sea_state_motion.py", "tests/test_sea_state_profiles.py",
    "tests/test_sea_state_task_contract.py",
)
_PROTECTED_ENTRY = ("RecoveryLedger", "probe", "evaluate_slot", "verify_sync")
_PROTECTED_CONSTANTS = (
    "BASE", "CHECKPOINT_SHA", "BUDGET", "STARTUP_SOLVES", "STARTUP_STEPS", "PRIOR", "H090", "TILT",
)
_HELPER = """
def _evaluation_config(config):
    waves = getattr(config, "sea_waves", None)
    if waves is not None:
        config = config.replace(sea_waves={str(seed): wave for seed, wave in waves.items()})
    return config.to_dict()
"""


def _git(root, *arguments, data=None):
    """Read binary output from Git in root using explicit arguments and optional stdin bytes."""
    return subprocess.run(
        ("git", *arguments), cwd=root, input=data, check=True, stdout=subprocess.PIPE,
    ).stdout


def _snapshot(root, revision, expected):
    """Read all registered input blobs from the exact Git commit and verify their SHA-256s."""
    if not isinstance(revision, str) or re.fullmatch("[0-9a-f]{40}", revision) is None:
        raise ValueError("Export equivalence requires full immutable Git commit IDs")
    if _git(root, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip() != revision:
        raise ValueError("Export equivalence source must be a Git commit")
    names = _git(root, "ls-tree", "-r", "--name-only", "-z", revision, "--", *_SOURCE_PATHS)
    paths = names.decode().rstrip("\0").split("\0")
    if set(paths) != set(expected):
        raise ValueError("Export equivalence source does not match the complete registered input path set")
    requests = "".join(f"{revision}:{path}\n" for path in paths).encode()
    stream = io.BytesIO(_git(root, "cat-file", "--batch", data=requests))
    scripts = {}
    for path in paths:
        header = stream.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"Absent registered Git source: {path}")
        content = stream.read(int(header[2]))
        if stream.read(1) != b"\n" or sha256(content).hexdigest() != expected[path]:
            raise ValueError(f"Changed registered Git source: {path}")
        if path in {_ENTRY, _RUNNER}:
            scripts[path] = ast.parse(content, filename=path)
    if stream.read(1):
        raise ValueError("Unexpected Git source bytes after the registered input paths")
    return scripts


def _definition(module, name):
    """Find exactly one top-level function or class definition named name."""
    found = [node for node in module.body if isinstance(
        node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    ) and node.name == name]
    if len(found) != 1:
        raise ValueError(f"Missing or repeated export-equivalence definition: {name}")
    return found[0]


def _equal(before, after):
    """Compare executable Python syntax independently of source locations and formatting."""
    return ast.dump(before) == ast.dump(after)


def _write_index(function, artifact):
    """Locate the unique top-level output/artifact.write_text expression in function."""
    found = []
    target = ast.parse(f'(output / "{artifact}").write_text', mode="eval").body
    for index, statement in enumerate(function.body):
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            if _equal(statement.value.func, target):
                found.append(index)
    if len(found) != 1:
        raise ValueError(f"Expected a single terminal artifact write for {artifact}")
    return found[0]


def _verify_runner(before, after):
    """Require the identical runner apart from formatting an already-completed episode config."""
    helper = _definition(after, "_evaluation_config")
    if ast.get_docstring(helper) is None:
        raise ValueError("The evaluation config serializer must explain its purpose")
    del helper.body[0]
    expected = ast.parse(_HELPER).body[0]
    if not _equal(helper, expected):
        raise ValueError("The config serializer must only copy the config and convert wave seed keys")
    after.body.remove(helper)

    function = _definition(before, "evaluate")
    episodes = _write_index(function, "episodes.json")
    output = _write_index(function, "manifest.json")
    csv_path = ast.parse('(output / "episodes.csv").open("w")', mode="eval").body
    csv_writes = [index for index, statement in enumerate(function.body)
                  if isinstance(statement, ast.With)
                  and any(_equal(item.context_expr, csv_path) for item in statement.items)]
    if len(csv_writes) != 1 or not episodes < csv_writes[0] < output:
        raise ValueError("The allowed config export must follow the original terminal episode writes")
    expected_value = ast.parse("task.cfg.to_dict()", mode="eval").body
    config = [node for node in ast.walk(function.body[output])
              if isinstance(node, ast.keyword) and node.arg == "config" and _equal(node.value, expected_value)]
    if len(config) != 1:
        raise ValueError("The original terminal artifact has no unique config export")
    config[0].value = ast.parse("_evaluation_config(task.cfg)", mode="eval").body
    if not _equal(before, after):
        raise ValueError("The evaluation runner changed outside the terminal config export")


def _assignment(module, name):
    """Find the unique top-level assignment to a protected evaluation constant."""
    found = [node for node in module.body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)]
    if len(found) != 1:
        raise ValueError(f"Missing or repeated export-equivalence constant: {name}")
    return found[0]


def _verify_entry(before, after):
    """Check the calibration, action, audit and bootstrap-through-close worker code verbatim in AST."""
    for name in _PROTECTED_ENTRY:
        if not _equal(_definition(before, name), _definition(after, name)):
            raise ValueError(f"The frozen worker execution path changed: {name}")
    for name in _PROTECTED_CONSTANTS:
        if not _equal(_assignment(before, name), _assignment(after, name)):
            raise ValueError(f"A frozen worker limit or input changed: {name}")
    imports = [[ast.dump(node) for node in module.body if isinstance(node, (ast.Import, ast.ImportFrom))]
               for module in (before, after)]
    if imports[0] != imports[1]:
        raise ValueError("The frozen worker's imported bindings changed")
    old_options = _definition(before, "worker_options")
    old_options.body.extend(ast.parse('parser.add_argument("--resume-formal-export", action="store_true")').body)
    if not _equal(old_options, _definition(after, "worker_options")):
        raise ValueError("The worker options changed beyond the formal export continuation selector")
    scopes = [[node for node in _definition(module, "worker").body if isinstance(node, ast.With)]
              for module in (before, after)]
    if any(len(found) != 1 for found in scopes):
        raise ValueError("Expected one worker bootstrap-through-close scope")
    old_scope, new_scope = scopes[0][0], scopes[1][0]
    cores = [index for index, statement in enumerate(old_scope.body) if isinstance(statement, ast.Try)]
    if len(cores) != 1:
        raise ValueError("Expected one bootstrap-through-close Try block")
    # Seed the pre-rollout pair gate with the already recorded first method's fingerprint.
    old_scope.body[cores[0]:cores[0]] = ast.parse("journal.pairs.update(paired)").body
    if not _equal(old_scope, new_scope):
        raise ValueError("The worker bootstrap-through-close scope changed outside the pair gate seed")


def verify_export_only(root, original_source, current_source, prior_hashes, current_hashes):
    """Return a JSON-ready code-equivalence proof for two registrations backed by exact Git blobs."""
    root = Path(root)
    changes = {name for name in prior_hashes if prior_hashes[name] != current_hashes.get(name)}
    additions = current_hashes.keys() - prior_hashes.keys()
    if (changes != {_ENTRY, _RUNNER} or prior_hashes.keys() - current_hashes.keys()
            or additions - _ALLOWED_ADDITIONS):
        raise ValueError("Source changed beyond the permitted formal export and bookkeeping files")
    before = _snapshot(root, original_source, prior_hashes)
    after = _snapshot(root, current_source, current_hashes)
    _verify_entry(before[_ENTRY], after[_ENTRY])
    _verify_runner(before[_RUNNER], after[_RUNNER])
    return dict(
        proof_version=1, original_source=original_source, current_source=current_source,
        unchanged_source_files=len(prior_hashes) - len(changes),
        changed_files={name: dict(prior_sha256=prior_hashes[name], current_sha256=current_hashes[name])
                       for name in sorted(changes)},
        added_files={name: current_hashes[name] for name in sorted(additions)},
        identical_entry_definitions=[*_PROTECTED_ENTRY, "worker.bootstrap_through_close"],
        runner_change="terminal manifest serialization via an isolated config copy",
    )
