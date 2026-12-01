"""Identify known native verifier conflicts before submitting a software contract."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from .contracts import Contract, digest, effective_checks, identifier, verifier_source


ALLOCATORS = {"TemporaryDirectory", "TemporaryFile", "NamedTemporaryFile",
              "SpooledTemporaryFile", "mkdtemp", "mkstemp"}


def tempfile_calls(tree, name):
    modules, functions = set(), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.asname or alias.name for alias in node.names if alias.name == "tempfile")
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "tempfile":
            for alias in node.names:
                if alias.name == "*":
                    functions.update({func: func for func in ALLOCATORS})
                elif alias.name in ALLOCATORS:
                    functions[alias.asname or alias.name] = alias.name
    findings = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        function = None
        if isinstance(callee, ast.Name):
            function = functions.get(callee.id)
        elif (isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name)
              and callee.value.id in modules and callee.attr in ALLOCATORS):
            function = callee.attr
        if function:
            findings.append(dict(checker=name, line=node.lineno, call="tempfile." + function))
    return sorted(findings, key=lambda finding: finding["line"])


def invalid_report():
    return dict(ok=False, status="INVALID_INPUT", canonical_contract_digest=None,
                checker_sha256={}, findings=[])


def inspect_contract(path):
    """Read a contract or a native submit packet from disk."""
    try:
        packet = json.loads(Path(path).read_bytes())
        if isinstance(packet, dict) and "action" in packet:
            if packet.keys() != {"request_id", "action", "contract"} or packet["action"] != "submit":
                raise ValueError("Expected a submit request")
            identifier(packet["request_id"])
            packet = packet["contract"]
    except (OSError, ValueError, TypeError) as exc:
        return {**invalid_report(), "error": str(exc)}
    return inspect_raw_contract(packet)


def inspect_raw_contract(packet, *, frozen_inputs=None):
    """Inspect driver bytes without executing checker code, including an already frozen copy."""
    from .controller import git

    report = invalid_report()
    try:
        contract = Contract.from_dict(packet)
        report["canonical_contract_digest"] = digest(contract.to_dict())
        # Use the native argv validator, with unique markers for the declared input paths.
        pins = {name: {"path": f"/preflight-input/{i}"} for i, name in enumerate(contract.verification_inputs)}
        names = {entry["path"]: name for name, entry in pins.items()}
        for check in effective_checks(contract, pins):
            driver = next(names[arg] for arg in check[1:] if arg in names)
            if driver in report["checker_sha256"]:
                continue
            if frozen_inputs is None:
                _, source, _ = verifier_source(contract, driver, git)
            else:
                source = Path(frozen_inputs[driver]["path"]).read_bytes()
            report["checker_sha256"][driver] = hashlib.sha256(source).hexdigest()
            tree = ast.parse(source, filename=driver)
            compile(tree, driver, "exec")
            report["findings"].extend(tempfile_calls(tree, driver))
        report["ok"] = not report["findings"]
        report["status"] = "NO_DIRECT_TEMPFILE_CONFLICT" if report["ok"] else "OWNER_FILESYSTEM_REQUIRED"
    except (OSError, ValueError, TypeError, SyntaxError, RuntimeError) as exc:
        report["error"] = str(exc)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract_or_request", type=Path)
    report = inspect_contract(parser.parse_args().contract_or_request)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
