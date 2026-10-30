"""CPU checks for the SWE command boundary; no benchmark or model inputs."""
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time
import unittest
import io
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class AvailabilityTest(unittest.TestCase):
    def test_sandbox_implementation_is_available(self):
        self.assertIsNotNone(importlib.util.find_spec("sdbench.swe_tools"))


class PreparationTest(unittest.TestCase):
    def test_selects_python3_compatible_universal_wheel(self):
        module = importlib.import_module("scripts.stage1.prepare_swe_environment")
        self.assertTrue(hasattr(module, "select_wheel"))
        candidate = {"filename": "pytz-2024.2-py2.py3-none-any.whl"}
        self.assertEqual(module.select_wheel([candidate]), candidate)

    def test_archive_rejects_parent_path_and_symlinks_before_extraction(self):
        spec = importlib.util.find_spec("scripts.stage1.prepare_swe_environment")
        self.assertIsNotNone(spec)
        module = importlib.import_module("scripts.stage1.prepare_swe_environment")
        for name, kind in (("root/../escape", tarfile.REGTYPE),
                           ("root/link", tarfile.SYMTYPE)):
            with self.subTest(name=name):
                archive = io.BytesIO()
                with tarfile.open(fileobj=archive, mode="w") as stream:
                    item = tarfile.TarInfo(name)
                    item.type = kind
                    item.linkname = "/etc/passwd"
                    stream.addfile(item)
                archive.seek(0)
                with tarfile.open(fileobj=archive) as stream:
                    with self.assertRaises(ValueError):
                        module.validate_archive_members(stream.getmembers(), "root")


class SnapshotVerificationTest(unittest.TestCase):
    """Mutate synthetic snapshots, never the archived upstream repository."""

    def setUp(self):
        self.module = importlib.import_module("scripts.stage1.prepare_swe_environment")
        parent = ROOT / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(
            dir=parent, prefix=time.strftime("%Y%m%d-%H%M%S-swe-snapshot-test-"))
        self.path = Path(self.directory.name)
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(self.make_writable)
        self.repository = self.path / "repository"
        self.source = self.repository / "source"
        (self.source / "tests").mkdir(parents=True)
        self.original = self.source / "tests/test_sample.py"
        self.original.write_text("def test_sample(): assert True\n")
        self.manifest_path = self.repository / "manifest.json"
        self.manifest = {
            "instance_id": self.module.TASK_ID,
            "repo": "marshmallow-code/marshmallow",
            "base_commit": self.module.COMMIT,
            "environment_setup_commit": self.module.SETUP_COMMIT,
            "version": "3.0",
            "files": [{"path": "tests/test_sample.py", "bytes": self.original.stat().st_size,
                       "sha256": self.module.digest(self.original)}],
        }
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.workspace = self.path / "repo"
        self.run_dir = self.path / "run"
        self.run_dir.mkdir()
        self.config = {
            "task_id": self.module.TASK_ID, "base_commit": self.module.COMMIT,
            "repository_path": str(self.repository), "workspace_path": str(self.workspace),
            "environment_path": "envs/swe-marshmallow-py310",
            "log_path": "outputs/logs/other/smoke/fixture.launcher.log",
            "source_manifest_sha256": self.module.digest(self.manifest_path),
        }
        self.seal_source()

    def make_writable(self):
        for path in [self.path, *self.path.rglob("*")]:
            if not path.is_symlink():
                path.chmod(path.stat().st_mode | 0o700)

    def seal_source(self):
        for path in [self.source, *self.source.rglob("*")]:
            if not path.is_symlink():
                path.chmod(0o555 if path.is_dir() else 0o444)

    def reject_before_sandbox(self):
        # This interception is only a tripwire: validation itself uses real files.
        with patch.object(self.module, "Sandbox", side_effect=RuntimeError("sandbox reached")) as call:
            try:
                self.module.verify_environment(
                    self.run_dir, self.config, time.monotonic() + 10, 0)
            except Exception as error:
                self.assertIsInstance(error, ValueError, repr(error))
            else:
                self.fail("invalid snapshot was accepted")
            call.assert_not_called()

    def test_rejects_wrong_manifest_task_or_commit_before_sandbox(self):
        for field in ("instance_id", "base_commit"):
            with self.subTest(field=field):
                bad = dict(self.manifest, **{field: "wrong"})
                self.manifest_path.write_text(json.dumps(bad))
                self.config["source_manifest_sha256"] = self.module.digest(self.manifest_path)
                self.reject_before_sandbox()

    def test_rejects_wrong_run_task_before_sandbox(self):
        self.config["task_id"] = "wrong"
        self.reject_before_sandbox()

    def test_rejects_manifest_changed_after_run_was_prepared(self):
        self.manifest_path.write_text(json.dumps(self.manifest) + "\n")
        self.reject_before_sandbox()

    def test_rejects_modified_source_before_sandbox(self):
        self.original.chmod(0o644)
        self.original.write_text("def test_sample(): assert False\n")
        self.seal_source()
        self.reject_before_sandbox()

    def test_rejects_missing_source_before_sandbox(self):
        self.original.parent.chmod(0o755)
        self.original.unlink()
        self.seal_source()
        self.reject_before_sandbox()

    def test_rejects_unlisted_source_before_sandbox(self):
        self.source.chmod(0o755)
        (self.source / "injected.py").write_text("raise RuntimeError('injected')\n")
        self.seal_source()
        self.reject_before_sandbox()

    def test_rejects_source_symlink_before_sandbox(self):
        self.original.parent.chmod(0o755)
        target = self.path / "elsewhere.py"
        target.write_bytes(self.original.read_bytes())
        self.original.unlink()
        self.original.symlink_to(target)
        self.seal_source()
        self.reject_before_sandbox()

    def test_rejects_changed_existing_workspace_before_sandbox(self):
        shutil.copytree(self.source, self.workspace)
        changed = self.workspace / "tests/test_sample.py"
        changed.chmod(0o644)
        changed.write_text("def test_sample(): assert False\n")
        self.reject_before_sandbox()

    def test_rejects_new_workspace_code_even_under_pytest_cache(self):
        shutil.copytree(self.source, self.workspace)
        self.workspace.chmod(0o755)
        (self.workspace / ".pytest_cache").mkdir()
        (self.workspace / ".pytest_cache/conftest.py").write_text("raise RuntimeError\n")
        self.reject_before_sandbox()

    def test_accepts_exact_existing_workspace_and_records_only_known_pytest_cache(self):
        self.assertTrue(hasattr(self.module, "validate_repository"))
        self.assertTrue(hasattr(self.module, "validate_workspace"))
        shutil.copytree(self.source, self.workspace)
        self.workspace.chmod(0o755)
        cache = (".pytest_cache/.gitignore", ".pytest_cache/CACHEDIR.TAG",
                 ".pytest_cache/README.md", ".pytest_cache/v/cache/nodeids",
                 ".pytest_cache/v/cache/stepwise")
        for name in cache:
            path = self.workspace / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("regenerable cache\n")
        entries, evidence = self.module.validate_repository(
            self.repository, expected_manifest_sha256=self.config["source_manifest_sha256"])
        checked = self.module.validate_workspace(self.workspace, entries)
        self.assertEqual(evidence["manifest_sha256"], self.config["source_manifest_sha256"])
        self.assertEqual(evidence["file_count"], 1)
        self.assertEqual(checked["file_count"], 1)
        self.assertEqual(checked["ignored_cache_files"], sorted(cache))


@unittest.skipIf(importlib.util.find_spec("sdbench.swe_tools") is None,
                 "Implementation not yet present")
class SandboxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = importlib.import_module("sdbench.swe_tools")

    def setUp(self):
        parent = ROOT / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(
            dir=parent, prefix=time.strftime("%Y%m%d-%H%M%S-swe-tools-test-"))
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        self.repo = self.path / "repo"
        self.repo.mkdir()
        self.env = ROOT / "envs/swe-tools-unit-test"
        if not self.env.exists():
            subprocess.run(
                ["/usr/bin/python3.10", "-m", "venv", "--without-pip", str(self.env)],
                check=True)
        log_base = ROOT / "outputs/logs/other/smoke"
        log_base.mkdir(parents=True, exist_ok=True)
        self.logs = Path(tempfile.mkdtemp(prefix="swe-tools-unit-test-", dir=log_base))
        self.addCleanup(shutil.rmtree, self.logs)
        self.sandbox = self.module.Sandbox(self.repo, self.env, self.logs)

    def test_rejects_absolute_parent_and_symlink_cwd_escape(self):
        (self.repo / "outside").symlink_to(self.path)
        for cwd in ("/", "..", "outside", "missing"):
            with self.subTest(cwd=cwd), self.assertRaises(ValueError):
                self.sandbox.run(["true"], cwd=cwd)

    def test_refuses_workspace_outside_single_run_repo(self):
        with self.assertRaises(ValueError):
            self.module.Sandbox(ROOT, self.env, self.logs)
        with self.assertRaises(ValueError):
            self.module.Sandbox(ROOT / "outputs/data", self.env, self.logs)

    def test_truncates_returned_bytes_but_keeps_complete_log(self):
        result = self.sandbox.run(
            ["python", "-c", "import sys; sys.stdout.write('x' * 20000)"],
            max_output_bytes=97)
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["output"], "x" * 97)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["output_bytes"], 20000)
        self.assertEqual(Path(result["log_path"]).read_bytes(), b"x" * 20000)

    def test_output_byte_limit_also_holds_at_a_unicode_boundary(self):
        result = self.sandbox.run(
            ["python", "-c", "print('é')"], max_output_bytes=1)
        self.assertLessEqual(len(result["output"].encode("utf-8")), 1)
        self.assertEqual(Path(result["log_path"]).read_bytes(), "é\n".encode())

    def test_timeout_still_applies_after_command_closes_stdout(self):
        result = self.sandbox.run(
            ["python", "-c", "import os,time; os.close(1); os.close(2); time.sleep(2)"],
            timeout_seconds=0.2)
        self.assertTrue(result["timed_out"])
        self.assertLess(result["elapsed_seconds"], 1)

    def test_timeout_kills_descendants_before_they_can_write(self):
        started = time.monotonic()
        result = self.sandbox.run(
            ["python", "-c",
             "import subprocess,time; subprocess.Popen(['python','-c',"
             "\"import time; time.sleep(1); open('/workspace/leaked','w').write('bad')\"]);"
             "time.sleep(10)"], timeout_seconds=0.2)
        self.assertTrue(result["timed_out"])
        self.assertNotEqual(result["exit_code"], 0)
        self.assertLess(time.monotonic() - started, 2)
        time.sleep(1.05)
        self.assertFalse((self.repo / "leaked").exists())

    def test_parent_exit_also_reaps_background_descendant(self):
        result = self.sandbox.run(
            ["python", "-c",
             "import subprocess; subprocess.Popen(['python','-c',"
             "\"import time; time.sleep(1); open('/workspace/leaked','w').write('bad')\"])"],
            timeout_seconds=2)
        self.assertEqual(result["exit_code"], 0)
        time.sleep(1.05)
        self.assertFalse((self.repo / "leaked").exists())

    def test_host_secrets_gpu_and_network_are_inaccessible(self):
        sensitive = self.path / "host-only-secret"
        sensitive.write_text("host sentinel")
        (self.repo / "escape").symlink_to(sensitive)
        code = """
import json, os, socket
paths = %s
state = {p: os.path.exists(p) for p in paths}
try:
    socket.create_connection(("1.1.1.1", 443), timeout=0.2)
    state["network"] = True
except OSError:
    state["network"] = False
state["inherited_secret"] = "SWE_TEST_SECRET" in os.environ
print(json.dumps(state))
""" % repr([str(sensitive), str(ROOT), str(Path.home()), "/workspace/escape",
             "/dev/nvidia0", "/proc/1/root" + str(sensitive)])
        os.environ["SWE_TEST_SECRET"] = "never inherited"
        self.addCleanup(os.environ.pop, "SWE_TEST_SECRET", None)
        result = self.sandbox.run(["python", "-c", code])
        self.assertEqual(result["exit_code"], 0, result["output"])
        self.assertTrue(all(value is False for value in json.loads(result["output"]).values()))

    def test_invalid_limits_fail_before_launch(self):
        for kwargs in ({"timeout_seconds": 0}, {"timeout_seconds": float("nan")},
                       {"timeout_seconds": 301}, {"max_output_bytes": -1},
                       {"max_output_bytes": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.sandbox.run(["true"], **kwargs)

    @unittest.skipUnless((ROOT / "envs/swe-marshmallow-py310").exists(),
                         "requires the prepared offline pytest environment")
    def test_collects_node_ids_despite_upstream_verbose_addopts(self):
        module = importlib.import_module("scripts.stage1.prepare_swe_environment")
        self.assertTrue(hasattr(module, "collect_tests"))
        (self.repo / "setup.cfg").write_text("[tool:pytest]\naddopts = -v\n")
        (self.repo / "tests").mkdir()
        (self.repo / "tests/test_sample.py").write_text("def test_sample(): assert True\n")
        sandbox = self.module.Sandbox(
            self.repo, ROOT / "envs/swe-marshmallow-py310", self.logs)
        result, nodeids = module.collect_tests(sandbox, 10)
        self.assertEqual(result["exit_code"], 0, result["output"])
        self.assertEqual(nodeids, ["tests/test_sample.py::test_sample"])


if __name__ == "__main__":
    unittest.main()
