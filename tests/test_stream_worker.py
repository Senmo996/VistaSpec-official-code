"""CPU-only persistent worker and subprocess lifecycle regression checks."""
from contextlib import redirect_stderr, redirect_stdout
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from sdbench.runtime import BackendFailure


ROOT = Path(__file__).resolve().parents[1]
CONFIG = {"backend": "fixture", "method": "ar", "model_id": "fixture@1"}


def request(identifier="r1"):
    return {
        "request_id": identifier, "benchmark": "fixture", "task_id": "task", "turn_id": 0,
        "messages": [{"role": "user", "content": "test"}],
        "generation": {"max_new_tokens": 1, "eos_token_ids": []},
    }


class Backend:
    def generate(self, req):
        response = {
            "request_id": req["request_id"], "backend": "fixture", "method": "ar",
            "model": "fixture@1", "status": "ok", "stop_reason": "length",
            "output_token_ids": [4], "output_text": "four", "timings": {}, "metrics": {},
        }
        cycles = [{
            "cycle_index": 0, "proposal_count": 0, "proposed_token_ids": [],
            "accepted_token_ids": [], "correction_token_id": 4, "committed_token_ids": [4],
        }]
        if req["request_id"] == "partial":
            raise BackendFailure(RuntimeError("fixture decode failed"), response, cycles)
        return response, cycles


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        base = ROOT / "outputs/tmp/smoke"
        base.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(
            dir=base, prefix=time.strftime("%Y%m%d-%H%M%S-stream-worker-test-"))
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        self.config = self.path / "config.json"
        self.config.write_text(json.dumps(CONFIG), encoding="utf-8")
        self.output = self.path / "results.jsonl"
        self.log = self.path / "worker.log"

    def records(self):
        return [json.loads(line) for line in self.output.read_text().splitlines()]


class StreamWorkerTest(WorkspaceTest):
    def run_worker(self, lines, factory=None):
        from sdbench.stream_worker import main
        with patch("sys.stdin", lines), \
             patch("sdbench.stream_worker.build_backend", factory or (lambda _: Backend())), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(["--config", str(self.config), "--output", str(self.output)])

    def test_two_requests_load_once_and_flush_before_next_input(self):
        loads = []
        def factory(config):
            loads.append(config)
            return Backend()
        def lines():
            yield json.dumps(request()) + "\n"
            self.assertEqual(len(self.records()), 1)
            yield json.dumps(request("r2")) + "\n"
        self.assertEqual(self.run_worker(lines(), factory), 0)
        self.assertEqual(len(loads), 1)
        self.assertEqual([r["response"]["request_id"] for r in self.records()], ["r1", "r2"])

    def test_partial_failure_preserves_trace_and_continues(self):
        lines = io.StringIO("\n".join(json.dumps(request(r)) for r in ["partial", "r2"]) + "\n")
        self.assertEqual(self.run_worker(lines), 1)
        records = self.records()
        self.assertEqual([r["response"]["status"] for r in records], ["error", "ok"])
        self.assertEqual(records[0]["response"]["output_token_ids"], [4])
        self.assertEqual(records[0]["cycles"][0]["committed_token_ids"], [4])

    def test_parse_blank_duplicate_and_invalid_id_each_produce_error_then_continue(self):
        invalid = request()
        invalid["request_id"] = []
        lines = ["{broken", "", json.dumps(request()), json.dumps(request()),
                 json.dumps(invalid), json.dumps(request("r2"))]
        self.assertEqual(self.run_worker(io.StringIO("\n".join(lines) + "\n")), 1)
        records = self.records()
        self.assertEqual(len(records), 6)
        self.assertEqual([r["response"]["status"] for r in records],
                         ["error", "error", "ok", "error", "error", "ok"])
        self.assertEqual(records[0]["response"]["error"]["stage"], "parse")
        self.assertEqual(records[3]["response"]["error"]["stage"], "duplicate_request_id")
        self.assertEqual(records[4]["response"]["error"]["stage"], "request")

    def test_load_failure_is_not_retried_for_later_request(self):
        loads = []
        def fail(config):
            loads.append(config)
            raise RuntimeError("cannot load fixture")
        lines = io.StringIO(json.dumps(request()) + "\n" + json.dumps(request("r2")) + "\n")
        self.assertEqual(self.run_worker(lines, fail), 1)
        self.assertEqual(len(loads), 1)
        self.assertEqual([r["response"]["error"]["stage"] for r in self.records()],
                         ["load", "load"])

    def test_existing_output_is_never_replaced(self):
        self.output.write_text("existing evidence\n")
        with self.assertRaises(FileExistsError):
            self.run_worker(io.StringIO(json.dumps(request()) + "\n"))
        self.assertEqual(self.output.read_text(), "existing evidence\n")

    def test_empty_input_is_failure(self):
        self.assertEqual(self.run_worker(io.StringIO("")), 1)
        self.assertEqual(self.output.read_text(), "")

    def test_unicode_surrogate_failure_is_serializable_and_later_request_runs(self):
        invalid = request()
        invalid["messages"][0]["content"] = "\ud800"
        lines = io.StringIO(json.dumps(invalid) + "\n" + json.dumps(request("r2")) + "\n")
        self.assertEqual(self.run_worker(lines), 1)
        records = self.records()
        self.assertEqual([r["response"]["status"] for r in records], ["error", "ok"])
        self.assertEqual(records[0]["response"]["request"]["messages"][0]["content"], "\ud800")

    def test_deep_json_failure_retains_original_line_and_later_request_runs(self):
        invalid = request()
        nested = "leaf"
        for _ in range(600):
            nested = [nested]
        invalid["extra"] = nested
        raw_line = json.dumps(invalid)
        lines = io.StringIO(raw_line + "\n" + json.dumps(request("r2")) + "\n")
        self.assertEqual(self.run_worker(lines), 1)
        records = self.records()
        self.assertEqual([r["response"]["status"] for r in records], ["error", "ok"])
        self.assertEqual(records[0]["response"]["error"]["stage"], "request")
        self.assertEqual(records[0]["response"]["request"]["raw_line"], raw_line)
        self.assertEqual(records[0]["response"]["request_id"], "r1")

    def test_deep_duplicate_retains_duplicate_error_and_later_request_runs(self):
        duplicate = request()
        nested = "leaf"
        for _ in range(600):
            nested = [nested]
        duplicate["extra"] = nested
        raw_line = json.dumps(duplicate)
        lines = io.StringIO(
            json.dumps(request()) + "\n" + raw_line + "\n" + json.dumps(request("r2")) + "\n")
        self.assertEqual(self.run_worker(lines), 1)
        records = self.records()
        self.assertEqual([r["response"]["status"] for r in records], ["ok", "error", "ok"])
        self.assertEqual(records[1]["response"]["error"]["stage"], "duplicate_request_id")
        self.assertEqual(records[1]["response"]["request"]["raw_line"], raw_line)


class ClientTest(WorkspaceTest):
    def client(self, *, source=None, timeout=2.0):
        from sdbench.client import StreamWorkerClient
        self.driver = self.path / "fixture_worker.py"
        fixture = (
            "import sys, os, json, time, signal, subprocess\n"
            "from pathlib import Path\n"
            f"sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'tests')!r}]\n"
            "from test_stream_worker import Backend\n"
            "import sdbench.stream_worker as worker\n"
            f"marker = Path({str(self.path / 'loaded.txt')!r})\n"
            "def factory(config):\n"
            "    with marker.open('a') as handle:\n"
            "        handle.write(os.environ['CUDA_VISIBLE_DEVICES'] + '\\n')\n"
            "    print('fixture model logging', flush=True)\n"
            "    return Backend()\n"
            "worker.build_backend = factory\n"
        )
        self.driver.write_text(fixture + (source or "sys.exit(worker.main())\n"))
        original = subprocess.Popen
        def launch(command, **kwargs):
            args = command[command.index("--config"):]
            return original([command[0], "-B", "-u", str(self.driver), *args], **kwargs)
        patcher = patch("sdbench.client.subprocess.Popen", side_effect=launch)
        patcher.start()
        self.addCleanup(patcher.stop)
        client = StreamWorkerClient(
            python=sys.executable, config=self.config, gpu_uuid="GPU-fixture",
            log_path=self.log, output_path=self.output, cwd=ROOT,
            request_timeout=timeout, shutdown_timeout=0.15)
        self.addCleanup(client.close)
        return client

    def test_context_two_requests_share_one_loaded_worker_and_separate_logs(self):
        with self.client() as client:
            first = client.send(request())
            second = client.send(request("r2"))
            self.assertEqual(first, self.records()[0])
            self.assertEqual(second, self.records()[1])
        self.assertEqual(client.returncode, 0)
        self.assertEqual((self.path / "loaded.txt").read_text().splitlines(), ["GPU-fixture"])
        self.assertIn("fixture model logging", self.log.read_text())
        self.assertNotIn("fixture model logging", self.output.read_text())

    def test_partial_error_is_exposed_unchanged_and_next_request_runs(self):
        from sdbench.client import WorkerResponseError
        client = self.client().__enter__()
        with self.assertRaises(WorkerResponseError) as raised:
            client.send(request("partial"))
        self.assertEqual(raised.exception.record, self.records()[0])
        self.assertEqual(raised.exception.record["response"]["output_token_ids"], [4])
        self.assertEqual(client.send(request("r2"))["response"]["status"], "ok")
        self.assertEqual(client.close(), 1)

    def test_duplicate_request_has_error_without_hanging(self):
        from sdbench.client import WorkerResponseError
        client = self.client().__enter__()
        client.send(request())
        with self.assertRaises(WorkerResponseError) as raised:
            client.send(request())
        self.assertEqual(raised.exception.record["response"]["error"]["stage"],
                         "duplicate_request_id")
        client.send(request("r2"))
        self.assertEqual(client.close(), 1)

    def test_context_reports_nonzero_exit_even_when_response_error_was_caught(self):
        from sdbench.client import WorkerExitedError, WorkerResponseError
        with self.assertRaises(WorkerExitedError):
            with self.client() as client:
                with self.assertRaises(WorkerResponseError):
                    client.send(request("partial"))

    def test_context_without_requests_is_an_explicit_empty_run(self):
        from sdbench.client import WorkerEmptyRunError
        with self.assertRaises(WorkerEmptyRunError):
            with self.client():
                pass

    def test_already_exited_worker_does_not_block_and_keeps_log(self):
        from sdbench.client import WorkerExitedError
        client = self.client(source="print('fixture early exit', flush=True)\nsys.exit(7)\n")
        client.__enter__()
        client.process.wait(timeout=2)
        with self.assertRaises(WorkerExitedError):
            client.send(request())
        self.assertEqual(client.returncode, 7)
        self.assertIn("fixture early exit", self.log.read_text())

    def test_exit_before_response_is_not_misreported_as_loading_timeout(self):
        from sdbench.client import WorkerExitedError
        source = (
            "sys.stdin.readline()\n"
            "output = Path(sys.argv[sys.argv.index('--output') + 1])\n"
            "output.open('x').close()\n"
            "sys.exit(0)\n"
        )
        with self.assertRaises(WorkerExitedError):
            with self.client(source=source) as client:
                client.send(request())
        self.assertEqual(self.output.read_bytes(), b"")

    def test_live_worker_without_output_times_out_and_is_reaped(self):
        from sdbench.client import WorkerTimeoutError
        client = self.client(source="time.sleep(60)\n", timeout=0.1).__enter__()
        started = time.monotonic()
        with self.assertRaises(WorkerTimeoutError):
            client.send(request())
        self.assertLess(time.monotonic() - started, 2)
        self.assertIsNotNone(client.process.poll())

    def test_pipe_write_is_also_bounded_by_request_timeout(self):
        from sdbench.client import WorkerTimeoutError
        client = self.client(source="time.sleep(60)\n", timeout=0.1).__enter__()
        req = request()
        req["messages"][0]["content"] = "x" * 300000
        started = time.monotonic()
        with self.assertRaises(WorkerTimeoutError):
            client.send(req)
        self.assertLess(time.monotonic() - started, 2)
        self.assertIsNotNone(client.process.poll())

    def test_timeout_kills_descendant_processes_even_if_term_is_ignored(self):
        from sdbench.client import WorkerTimeoutError
        child_pid = self.path / "child.pid"
        child_source = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
        source = (
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"child = subprocess.Popen([sys.executable, '-c', {child_source!r}])\n"
            f"Path({str(child_pid)!r}).write_text(str(child.pid))\n"
            "time.sleep(60)\n"
        )
        client = self.client(source=source, timeout=0.3).__enter__()
        with self.assertRaises(WorkerTimeoutError):
            client.send(request())
        self.assertIsNotNone(client.process.poll())
        pid = int(child_pid.read_text())
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists():
            self.assertEqual(stat.read_text().split()[2], "Z")

    def test_existing_output_or_log_is_refused_before_process_spawn(self):
        for field in ("output", "log"):
            with self.subTest(field=field):
                path = getattr(self, field)
                path.write_text("prior evidence\n")
                client = self.client()
                with self.assertRaises(FileExistsError):
                    client.__enter__()
                self.assertEqual(path.read_text(), "prior evidence\n")
                path.unlink()

    def assert_protocol_failure(self, mutation):
        from sdbench.client import WorkerProtocolError
        source = (
            "raw = json.loads(sys.stdin.readline())\n"
            "record = next(worker.execute_requests([raw], json.loads("
            "Path(sys.argv[sys.argv.index('--config') + 1]).read_text()), factory))\n"
            "if '--worker-session' in sys.argv:\n"
            "    record['worker_session'] = sys.argv[sys.argv.index('--worker-session') + 1]\n"
            + mutation + "\n"
            "output = Path(sys.argv[sys.argv.index('--output') + 1])\n"
            "with output.open('x') as handle:\n"
            "    handle.write(json.dumps(record) + '\\n')\n"
            "time.sleep(60)\n"
        )
        with self.assertRaises(WorkerProtocolError) as raised:
            with self.client(source=source) as client:
                client.send(request())
        self.assertEqual(raised.exception.record, self.records()[0])
        self.assertIsNotNone(client.process.poll())

    def test_invalid_trace_is_not_accepted(self):
        self.assert_protocol_failure("record['cycles'][0]['committed_token_ids'] = [99]")
        self.assertEqual(self.records()[0]["cycles"][0]["committed_token_ids"], [99])

    def test_null_trace_is_not_accepted(self):
        self.assert_protocol_failure("record['cycles'] = None")

    def test_wrong_request_id_is_not_accepted(self):
        self.assert_protocol_failure("record['response']['request_id'] = 'other'")

    def test_wrong_method_is_not_accepted(self):
        self.assert_protocol_failure("record['response']['method'] = 'other'")

    def test_wrong_request_fingerprint_is_not_accepted(self):
        self.assert_protocol_failure("record['response']['request_fingerprint'] = 'other'")

    def test_response_from_another_worker_session_is_not_accepted(self):
        self.assert_protocol_failure("record['worker_session'] = 'another-worker'")

    def test_racing_clients_cannot_accept_each_others_shared_output(self):
        from sdbench.client import StreamWorkerClient, WorkerProtocolError
        gate = self.path / "start-workers"
        source = (
            f"while not Path({str(gate)!r}).exists():\n"
            "    time.sleep(0.01)\n"
            "try:\n"
            "    sys.exit(worker.main())\n"
            "except FileExistsError:\n"
            "    sys.stdin.readline()\n"
            "    time.sleep(60)\n"
        )
        first = self.client(source=source).__enter__()
        second = StreamWorkerClient(
            python=sys.executable, config=self.config, gpu_uuid="GPU-fixture",
            log_path=self.path / "second.log", output_path=self.output, cwd=ROOT,
            request_timeout=2, shutdown_timeout=0.15)
        self.addCleanup(second.close)
        second.__enter__()
        gate.touch()
        def send(client):
            try:
                return client.send(request())
            except WorkerProtocolError as error:
                return error
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [future.result(timeout=3) for future in
                       [pool.submit(send, first), pool.submit(send, second)]]
        self.assertEqual(sum(isinstance(result, dict) for result in results), 1)
        self.assertEqual(sum(isinstance(result, WorkerProtocolError) for result in results), 1)
        self.assertEqual(len(self.records()), 1)
        self.assertEqual(sum(client.close() == 0 for client in (first, second)), 1)

    def test_deep_response_validation_failure_retains_record(self):
        self.assert_protocol_failure(
            "nested = 'leaf'\n"
            "for _ in range(600):\n"
            "    nested = [nested]\n"
            "record['response']['metadata'] = {'deep': nested}")

    def test_invalid_partial_failure_is_reported_without_repair(self):
        from sdbench.client import WorkerResponseError
        source = (
            "class Invalid(Backend):\n"
            "    def generate(self, request):\n"
            "        response, cycles = super().generate(request)\n"
            "        response['output_token_ids'] = [99]\n"
            "        return response, cycles\n"
            "worker.build_backend = lambda _: Invalid()\n"
            "sys.exit(worker.main())\n"
        )
        client = self.client(source=source).__enter__()
        with self.assertRaises(WorkerResponseError) as raised:
            client.send(request())
        self.assertEqual(raised.exception.record, self.records()[0])
        self.assertIn("trace", raised.exception.validation_error)
        self.assertEqual(self.records()[0]["response"]["output_token_ids"], [99])
        self.assertEqual(self.records()[0]["cycles"][0]["committed_token_ids"], [4])
        self.assertEqual(client.close(), 1)

    def test_interrupted_graceful_wait_still_kills_the_owned_group(self):
        client = self.client(source="time.sleep(60)\n").__enter__()
        original = client.process.wait
        calls = []
        def wait(*args, **kwargs):
            calls.append(True)
            if len(calls) == 1:
                raise InterruptedError("fixture stop while closing")
            return original(*args, **kwargs)
        with patch.object(client.process, "wait", side_effect=wait):
            with self.assertRaises(InterruptedError):
                client.close()
        try:
            self.assertIsNotNone(client.process.poll())
        finally:
            if client.process.poll() is None:
                os.killpg(client.process.pid, signal.SIGKILL)
                client.process.wait(timeout=2)


if __name__ == "__main__":
    unittest.main()
