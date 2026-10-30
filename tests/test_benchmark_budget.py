"""Wall-clock supervision with synthetic local work only; no datasets or GPU."""
from contextlib import redirect_stdout
from datetime import datetime
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/stage1/prepare_benchmark_data.py"


class PreparationBudgetTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("preparation_budget_test_module", SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        base = Path("outputs/tmp/smoke")
        base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(
            dir=base, prefix=datetime.now().strftime("%Y%m%d-%H%M%S") + "-benchmark-budget-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def run_record(self, seconds):
        run_dir = self.root / "run"
        run_dir.mkdir()
        run = {
            "run_tag": "synthetic-budget", "run_type": "smoke",
            "budget": {"max_seconds": seconds, "max_new_bytes": 4096},
            "log": "synthetic.log", "status": "synthetic.status",
        }
        (run_dir / "run.json").write_text(json.dumps(run))
        return run_dir

    def test_main_interrupts_slow_cpu_stage_and_preserves_partial_files(self):
        run_dir = self.run_record(0.12)
        marker = self.root / "partial-kept.txt"
        parquet = ModuleType("pyarrow.parquet")

        def slow_read_table(_path):
            marker.write_text("already produced")
            # Simulates a blocking native decode/import/CPU stage after download.
            time.sleep(0.8)
            return SimpleNamespace(to_pylist=lambda: [])

        parquet.read_table = slow_read_table
        arrow = ModuleType("pyarrow")
        arrow.parquet = parquet
        pillow = ModuleType("PIL")
        pillow.Image = SimpleNamespace()

        def local_download(_url, destination, *_args):
            destination.write_bytes(b"synthetic-only")

        patches = {
            "pyarrow": arrow, "pyarrow.parquet": parquet, "PIL": pillow,
        }
        start = time.monotonic()
        with patch.dict(sys.modules, patches), \
                patch.object(self.module, "ROOT", self.root), \
                patch.object(self.module, "download", local_download), \
                patch.object(self.module.subprocess, "check_output",
                             return_value=self.module.MMBC_REVISION), \
                patch.object(self.module, "run_command", create=True,
                             return_value=SimpleNamespace(
                                 stdout=self.module.MMBC_REVISION, returncode=0)), \
                patch.object(sys, "argv", [str(SCRIPT), str(run_dir)]), \
                redirect_stdout(io.StringIO()):
            code = self.module.main()
        elapsed = time.monotonic() - start
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertLess(elapsed, 0.65, "CPU/native stage exceeded the complete run budget")
        self.assertEqual(code, 1)
        self.assertEqual(summary["error_type"], "RunBudgetExceeded")
        self.assertTrue(summary["timed_out"])
        self.assertEqual(marker.read_text(), "already produced")

    def test_deadline_supervisor_returns_success_and_propagates_failure(self):
        self.assertTrue(hasattr(self.module, "run_with_deadline"),
                        "the complete preparation must have a deadline supervisor")
        result = self.module.run_with_deadline(lambda: {"value": 3}, time.monotonic() + 1)
        self.assertEqual(result, {"value": 3})
        with self.assertRaisesRegex(RuntimeError, "ValueError"):
            self.module.run_with_deadline(
                lambda: (_ for _ in ()).throw(ValueError("private payload")),
                time.monotonic() + 1)

    def test_main_caps_budget_and_keeps_successful_result(self):
        run_dir = self.run_record(601)

        def prepare(_run, _budget, summary, deadline):
            self.assertLessEqual(deadline - time.monotonic(), 600)
            return dict(summary, conclusion="synthetic_success", exit_code=0)

        with patch.object(self.module, "prepare", prepare), \
                patch.object(sys, "argv", [str(SCRIPT), str(run_dir)]), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(self.module.main(), 0)
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(summary["max_seconds"], 600)
        self.assertEqual(summary["conclusion"], "synthetic_success")
        self.assertFalse(summary["timed_out"])

    def test_main_records_worker_failure_without_losing_transfer_count(self):
        run_dir = self.run_record(1)

        def prepare(_run, budget, _summary, _deadline):
            budget["transfer_counter"].value = 123
            raise ValueError("private payload")

        with patch.object(self.module, "prepare", prepare), \
                patch.object(sys, "argv", [str(SCRIPT), str(run_dir)]), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(self.module.main(), 1)
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(summary["error_type"], "ValueError")
        self.assertEqual(summary["downloaded_bytes"], 123)
        self.assertNotIn("private payload", json.dumps(summary))
        self.assertFalse(summary["timed_out"])

    def test_expired_subprocess_budget_does_not_launch(self):
        self.assertTrue(hasattr(self.module, "run_command"),
                        "subprocesses must consume the remaining run budget")
        marker = self.root / "should-not-exist"
        command = [sys.executable, "-c",
                   "from pathlib import Path; import sys; Path(sys.argv[1]).touch()",
                   str(marker)]
        with self.assertRaises(TimeoutError):
            self.module.run_command(command, deadline=time.monotonic() - 1, limit=60)
        self.assertFalse(marker.exists())

    def test_command_timeout_reaps_its_direct_child(self):
        self.assertTrue(hasattr(self.module, "run_command"),
                        "subprocesses must consume the remaining run budget")
        pid_file = self.root / "command.pid"
        command = [sys.executable, "-c",
                   "import os,sys,time; from pathlib import Path; "
                   "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(2)",
                   str(pid_file)]
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.module.run_command(command, deadline=start + 0.2, limit=60)
        self.assertLess(time.monotonic() - start, 0.8)
        pid = int(pid_file.read_text())
        self.assertFalse(Path(f"/proc/{pid}").exists(), "direct child was not reaped")

    def test_supervisor_kills_subprocess_and_descendant_on_budget_expiry(self):
        self.assertTrue(hasattr(self.module, "run_with_deadline"),
                        "preparation timeout must clean its whole process group")
        pid_file = self.root / "child-pids.json"
        child_code = (
            "import os,sys,time,json,subprocess; from pathlib import Path; "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(5)']); "
            "Path(sys.argv[1]).write_text(json.dumps([os.getpid(),p.pid])); time.sleep(5)"
        )

        def spawn_and_block():
            child = self.module.subprocess.Popen(
                [sys.executable, "-c", child_code, str(pid_file)])
            time.sleep(5)
            return child.wait()

        try:
            with self.assertRaises(TimeoutError):
                self.module.run_with_deadline(spawn_and_block, time.monotonic() + 0.3)
            pids = json.loads(pid_file.read_text())
            for pid in pids:
                status = Path(f"/proc/{pid}/status")
                if status.exists():
                    self.assertRegex(status.read_text(), r"State:\s+Z",
                                     "a preparation descendant is still running")
        finally:
            # Cleanup only synthetic PIDs if a deliberately failing regression
            # leaves processes alive.
            if pid_file.exists():
                for pid in json.loads(pid_file.read_text()):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


if __name__ == "__main__":
    unittest.main()
