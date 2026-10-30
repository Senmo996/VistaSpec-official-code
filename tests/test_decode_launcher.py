import unittest
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import signal
import tempfile
import time
from unittest.mock import Mock, patch

from scripts.decode.run_decode_matrix import finalize_worker, stop_process
from sdbench.worker import execute_requests
from test_worker import CONFIG, Backend, request


class DecodeLauncherTest(unittest.TestCase):
    def check_jsonl_matrix(self, *, input_ascii, output_ascii):
        from scripts.decode import run_decode_matrix as script
        parent = Path(__file__).resolve().parents[1] / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        text = "before\u0085middle\u2028next\u2029after 中文 😀"
        class MetadataBackend(Backend):
            def generate(self, req):
                response, cycles = super().generate(req)
                response["output_text"] = text
                response["metadata"] = {"comparison": {"resolved_generation": {
                    "eos_token_ids": [], "max_new_tokens": 1}, "target_revision": "fixture@1"}}
                return response, cycles
        with tempfile.TemporaryDirectory(
                dir=parent, prefix=time.strftime("%Y%m%d-%H%M%S-matrix-jsonl-test-")) as directory:
            root = Path(directory)
            run_dir = root / "run"
            run_dir.mkdir()
            requests = [request(), request("last")]
            requests[0]["messages"][0]["content"] = text
            (run_dir / "requests.jsonl").write_text("\n".join(
                json.dumps(req, ensure_ascii=input_ascii) for req in requests) + "\n", encoding="utf-8")
            workers = [{"name": name, "config": CONFIG, "min_free_mib": 1,
                        "python": "fake-python", "log": f"{name}.log", "status": f"{name}.status",
                        **({"reference": "reference"} if name == "candidate" else {})}
                       for name in ("reference", "candidate")]
            (run_dir / "run.json").write_text(json.dumps({
                "run_tag": "fixture-jsonl", "run_type": "smoke", "workers": workers,
                "gpu_uuid": "not-a-real-gpu", "wait_log": "wait.log",
                "temporary_directory": ".", "launcher_log": "launcher.log", "status_file": "status",
                "budget": {"total_seconds": 30, "worker_seconds": 10, "gpu_wait_seconds": 1},
            }), encoding="utf-8")
            expected = list(execute_requests(requests, CONFIG, lambda _: MetadataBackend()))
            def launch(command, **_kwargs):
                output = Path(command[command.index("--output") + 1])
                with output.open("x", encoding="utf-8") as handle:
                    for record in expected:
                        handle.write(json.dumps(record, ensure_ascii=output_ascii) + "\n")
                return Mock(returncode=0)
            with patch.object(script, "ROOT", root), \
                    patch.object(script, "wait_gpu", return_value=1), \
                    patch.object(script.subprocess, "Popen", side_effect=launch), \
                    patch.object(script, "stop_process"), \
                    patch.object(script.signal, "signal"), redirect_stdout(io.StringIO()):
                try:
                    code = script.main(run_dir)
                except json.JSONDecodeError as error:
                    self.fail(f"matrix split a JSONL request inside a string: {error}")
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(code, 0, summary["failure"])
            self.assertEqual(summary["status"], "passed")
            self.assertEqual(summary["request_count"], 2)
            self.assertTrue(summary["comparison"]["passed"])
            self.assertEqual(len(summary["comparison"]["comparisons"]), 2)
            for worker in workers:
                with (run_dir / "results" / f"{worker['name']}.jsonl").open(encoding="utf-8") as handle:
                    records = [json.loads(line) for line in handle]
                self.assertEqual(records, expected)
                self.assertEqual(records[0]["response"]["request"]["messages"], requests[0]["messages"])
                self.assertEqual(records[1]["response"]["output_text"], text)
                self.assertEqual(records[1]["cycles"][0]["committed_token_ids"], [4])

    def test_matrix_reads_literal_unicode_separators_in_request_file(self):
        self.check_jsonl_matrix(input_ascii=False, output_ascii=True)

    def test_matrix_reads_literal_unicode_separators_in_worker_output_and_embedded_request(self):
        self.check_jsonl_matrix(input_ascii=True, output_ascii=False)

    def test_exited_group_leader_does_not_leave_descendants_running(self):
        process = Mock(pid=12345)
        process.poll.return_value = 0
        with patch("scripts.decode.run_decode_matrix.os.killpg") as kill:
            stop_process(process)
        kill.assert_called_once_with(12345, signal.SIGKILL)

    def test_signal_during_cleanup_is_delayed_until_status_is_saved(self):
        record = {"name": "fixture"}
        def stop(_):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        with patch("scripts.decode.run_decode_matrix.stop_process", side_effect=stop), \
             patch("scripts.decode.run_decode_matrix.write_json") as write:
            with self.assertRaises(InterruptedError):
                finalize_worker(Mock(returncode=-15), record, "status.json")
        self.assertEqual(write.call_count, 1)
        self.assertEqual(record["pending_stop_signal"], signal.SIGTERM)

    def test_cleanup_failure_still_preserves_worker_state(self):
        process = Mock(returncode=None)
        record = {"name": "fixture"}
        with patch("scripts.decode.run_decode_matrix.stop_process", side_effect=TimeoutError("still running")), \
             patch("scripts.decode.run_decode_matrix.write_json") as write:
            with self.assertRaisesRegex(RuntimeError, "cleanup"):
                finalize_worker(process, record, "status.json")
        self.assertEqual(write.call_count, 1)
        self.assertIn("still running", record["cleanup_error"])
        self.assertIsNone(record["exit_code"])
        self.assertIn("finished_at", record)


if __name__ == "__main__":
    unittest.main()
