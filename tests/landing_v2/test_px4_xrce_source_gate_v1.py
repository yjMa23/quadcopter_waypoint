"""Offline regressions for the bounded XRCE source gate."""

from pathlib import Path
import importlib.util
import os
import tempfile
import unittest


MODULE_PATH = Path(__file__).parents[2] / "scripts/landing/px4_xrce_source_gate_v1.py"
SPEC = importlib.util.spec_from_file_location("xrce_gate", MODULE_PATH)
assert SPEC and SPEC.loader
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


class XrceSourceGateTests(unittest.TestCase):
    """Exercise pure CMake checks and bounded temporary tree inspection."""

    def test_clean_pinned_dependency(self):
        """Accept a literal declaration pinned to a full commit and then used."""
        text = "FetchContent_Declare(dep GIT_REPOSITORY x GIT_TAG " + gate.OFFICIAL_COMMIT + ")\nFetchContent_MakeAvailable(dep)"
        self.assertEqual([], gate.audit_cmake_text(text))

    def test_download(self):
        """Reject CMake download behavior."""
        self.assertTrue(any("DOWNLOAD" in x for x in gate.audit_cmake_text("file(DOWNLOAD x y)")))

    def test_execution_and_external_project(self):
        """Reject command execution and ExternalProject graphs."""
        result = gate.audit_cmake_text("execute_process(COMMAND tool)\nExternalProject_Add(x)")
        self.assertTrue(any("EXECUTE_PROCESS" in x for x in result))
        self.assertTrue(any("EXTERNALPROJECT" in x for x in result))

    def test_populate(self):
        """Reject explicit FetchContent population."""
        self.assertTrue(any("FETCHCONTENT_POPULATE" in x for x in gate.audit_cmake_text("FetchContent_Populate(x)")))

    def test_dynamic_and_undeclared(self):
        """Reject dynamic and undeclared MakeAvailable dependencies."""
        result = gate.audit_cmake_text("FetchContent_MakeAvailable(${x} other)")
        self.assertTrue(any("DYNAMIC" in x for x in result))
        self.assertTrue(any("UNDECLARED" in x for x in result))

    def test_unpinned(self):
        """Reject moving Git references."""
        result = gate.audit_cmake_text("FetchContent_Declare(x GIT_REPOSITORY y GIT_TAG main)")
        self.assertTrue(any("UNPINNED" in x for x in result))

    def test_url_rejects_missing_weak_short_and_legacy_hashes(self):
        """Reject URL declarations unless they carry an exact SHA256 digest."""
        cases = [
            "FetchContent_Declare(dep URL https://example.invalid/a.zip)",
            "FetchContent_Declare(dep URL https://example.invalid/a.zip URL_HASH MD5=" + "a" * 32 + ")",
            "FetchContent_Declare(dep URL https://example.invalid/a.zip URL_HASH SHA256=abc)",
            "FetchContent_Declare(dep URL https://example.invalid/a.zip URL_MD5 " + "a" * 32 + ")",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertTrue(any("UNPINNED" in item for item in gate.audit_cmake_text(text)))

    def test_url_rejects_dynamic_values_and_accepts_exact_pin(self):
        """Reject dynamic URL inputs while accepting a fully literal SHA256 pin."""
        digest = "b" * 64
        dynamic_cases = [
            f"FetchContent_Declare(dep URL ${{url}} URL_HASH SHA256={digest})",
            "FetchContent_Declare(dep URL https://example.invalid/a.zip URL_HASH SHA256=${dynamic})",
            f"FetchContent_Declare(dep URL https://example.invalid/a.zip URL_HASH SHA256={digest} URL ${{other}})",
        ]
        for text in dynamic_cases:
            with self.subTest(text=text):
                self.assertTrue(gate.audit_cmake_text(text))
        pinned = f"FetchContent_Declare(dep URL https://example.invalid/a.zip URL_HASH SHA256={digest})"
        self.assertEqual([], gate.audit_cmake_text(pinned))

    def test_url_rejects_missing_value_before_hash_keyword(self):
        """Reject a URL keyword whose next token starts another argument."""
        digest = "c" * 64
        text = f"FetchContent_Declare(dep URL URL_HASH SHA256={digest})"
        self.assertTrue(any("AMBIGUOUS" in item for item in gate.audit_cmake_text(text)))

    def test_malformed(self):
        """Reject unbalanced CMake syntax."""
        self.assertTrue(any("AMBIGUOUS" in x for x in gate.audit_cmake_text("project(x")))

    def test_dynamic_command_name(self):
        """Reject variable expansion where a CMake command name is required."""
        result = gate.audit_cmake_text("${cmd}(COMMAND evil)")
        self.assertTrue(any("AMBIGUOUS" in x for x in result))

    def test_missing_source_and_fences(self):
        """Keep missing source blocked and qualification fields immutable."""
        result = gate.inspect_source(Path("/unlikely-xrce-missing-test-v1"))
        self.assertEqual(("BLOCKED", "NOT_QUALIFIED", "NOT_COMPLETE"),
                         (result["status"], result["qualification"], result["final_method"]))

    def test_symlink_entry(self):
        """Reject symlinks inside an otherwise local tree."""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "target").write_text("", encoding="utf-8")
            os.symlink(root / "target", root / "link")
            self.assertEqual("BLOCKED", gate.inspect_source(root)["status"])

    def test_empty_and_non_cmake_source(self):
        """Reject trees that do not contain a recognizable CMake source graph."""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.assertEqual("BLOCKED", gate.inspect_source(root)["status"])
            (root / "README.md").write_text("source", encoding="utf-8")
            self.assertEqual("BLOCKED", gate.inspect_source(root)["status"])

    def test_file_count_limit(self):
        """Reject trees exceeding the configured file-count bound."""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            original = gate.MAX_FILES
            gate.MAX_FILES = 1
            try:
                (root / "a").write_text("", encoding="utf-8")
                (root / "b").write_text("", encoding="utf-8")
                self.assertEqual("BLOCKED", gate.inspect_source(root)["status"])
            finally:
                gate.MAX_FILES = original

    def test_size_limits(self):
        """Reject both individual and aggregate byte excesses."""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            per_file, total = gate.MAX_FILE_BYTES, gate.MAX_TOTAL_BYTES
            try:
                gate.MAX_FILE_BYTES = 2
                (root / "large").write_text("abc", encoding="utf-8")
                self.assertEqual("BLOCKED", gate.inspect_source(root)["status"])
                (root / "large").unlink()
                gate.MAX_FILE_BYTES, gate.MAX_TOTAL_BYTES = 10, 2
                (root / "a").write_text("aa", encoding="utf-8")
                (root / "b").write_text("b", encoding="utf-8")
                self.assertEqual("BLOCKED", gate.inspect_source(root)["status"])
            finally:
                gate.MAX_FILE_BYTES, gate.MAX_TOTAL_BYTES = per_file, total


if __name__ == "__main__":
    unittest.main()
