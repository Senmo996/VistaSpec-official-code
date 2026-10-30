import unittest
import json
import gc
from contextlib import contextmanager, redirect_stdout
import io
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
import weakref

from sdbench.worker import execute_requests
from sdbench.runtime import BackendFailure


CONFIG = {"backend": "fixture", "method": "ar", "model_id": "fixture@1"}


def request(identifier="r1"):
    return {
        "request_id": identifier, "benchmark": "fixture", "task_id": "t1", "turn_id": 0,
        "messages": [{"role": "user", "content": "test"}],
        "generation": {"max_new_tokens": 1, "eos_token_ids": []},
    }


class Backend:
    def generate(self, req):
        return {
            "request_id": req["request_id"], "backend": "fixture", "method": "ar",
            "model": "fixture@1", "status": "ok", "stop_reason": "length",
            "output_token_ids": [4], "output_text": "four", "timings": {}, "metrics": {},
        }, [{
            "cycle_index": 0, "proposal_count": 0, "proposed_token_ids": [],
            "accepted_token_ids": [], "correction_token_id": 4, "committed_token_ids": [4],
        }]


class WorkerTest(unittest.TestCase):
    def temporary(self):
        parent = Path(__file__).resolve().parents[1] / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(
            dir=parent, prefix=time.strftime("%Y%m%d-%H%M%S-batch-jsonl-test-"))

    def run_cli(self, directory, requests, backend, *, ensure_ascii=True):
        from sdbench.worker import main
        directory = Path(directory)
        config = directory / "config.json"
        source = directory / "requests.jsonl"
        output = directory / "output.jsonl"
        config.write_text(json.dumps(CONFIG), encoding="utf-8")
        source.write_text("\n".join(json.dumps(req, ensure_ascii=ensure_ascii)
                                    for req in requests) + "\n", encoding="utf-8")
        with patch("sdbench.worker.execute_requests", side_effect=lambda rs, cfg: execute_requests(
                rs, cfg, lambda _: backend)), redirect_stdout(io.StringIO()):
            try:
                code = main(["--config", str(config), "--requests", str(source),
                             "--output", str(output)])
            except (json.JSONDecodeError, UnicodeEncodeError) as error:
                self.fail(f"JSONL transport lost a record: {type(error).__name__}: {error}")
        return code, output

    def test_cli_literal_unicode_separators_keep_requests_and_later_records(self):
        for separator in ("\u0085", "\u2028", "\u2029"):
            with self.subTest(separator=repr(separator)), self.temporary() as directory:
                first, invalid, last = request(), request("invalid"), request("last")
                first["messages"][0]["content"] = f"before{separator}after"
                invalid["messages"][0]["content"] = f"failed{separator}request"
                invalid["generation"]["temperature"] = 1.0
                code, output = self.run_cli(directory, [first, invalid, last], Backend(),
                                            ensure_ascii=False)
                self.assertEqual(code, 1)
                with output.open(encoding="utf-8") as handle:
                    records = [json.loads(line) for line in handle]
                self.assertEqual([r["response"]["request_id"] for r in records],
                                 ["r1", "invalid", "last"])
                self.assertEqual([r["response"]["status"] for r in records], ["ok", "error", "ok"])
                self.assertEqual(records[0]["response"]["request"]["messages"], first["messages"])
                self.assertEqual(records[1]["response"]["request"], invalid)
                self.assertEqual(records[2]["cycles"][0]["committed_token_ids"], [4])

    def test_cli_ascii_transport_preserves_output_embedded_request_and_full_trace(self):
        text = "before\u0085middle\u2028next\u2029after 中文 😀\nlast"
        class FullOutput(Backend):
            def generate(self, req):
                response, cycles = super().generate(req)
                response.update(output_text=text, output_token_ids=[4, 5])
                cycles.append({**cycles[0], "cycle_index": 1,
                               "correction_token_id": 5, "committed_token_ids": [5]})
                return response, cycles
        first, last = request(), request("last")
        for req in (first, last):
            req["generation"]["max_new_tokens"] = 2
            req["messages"][0]["content"] = text
        with self.temporary() as directory:
            code, output = self.run_cli(directory, [first, last], FullOutput())
            self.assertEqual(code, 0)
            payload = output.read_bytes()
            self.assertTrue(payload.isascii(), "batch JSONL must use reversible ASCII escapes")
            records = [json.loads(line) for line in payload.split(b"\n") if line]
            self.assertEqual(len(records), 2)
            for record in records:
                self.assertEqual(record["response"]["output_text"], text)
                self.assertEqual(record["response"]["request"]["messages"], first["messages"])
                self.assertEqual(record["response"]["output_token_ids"], [4, 5])
                self.assertEqual([cycle["committed_token_ids"] for cycle in record["cycles"]],
                                 [[4], [5]])

    def test_cli_surrogate_in_request_keeps_failure_evidence_and_later_success(self):
        invalid = request("invalid")
        invalid["messages"][0]["content"] = "unpaired \ud800"
        with self.temporary() as directory:
            code, output = self.run_cli(directory, [invalid, request("last")], Backend())
            self.assertEqual(code, 1)
            records = [json.loads(line) for line in output.read_bytes().split(b"\n") if line]
            self.assertEqual([r["response"]["status"] for r in records], ["error", "ok"])
            self.assertEqual(records[0]["response"]["request"]["messages"], invalid["messages"])
            self.assertEqual(records[0]["response"]["error"]["type"], "UnicodeEncodeError")
            self.assertEqual(records[0]["response"]["output_token_ids"], [4])
            self.assertEqual(records[0]["cycles"][0]["committed_token_ids"], [4])
            self.assertEqual(records[1]["response"]["request_id"], "last")

    def test_cli_surrogate_in_partial_failure_keeps_trace_and_later_success(self):
        class Partial(Backend):
            def generate(self, req):
                response, cycles = super().generate(req)
                if req["request_id"] == "r1":
                    response["output_text"] = "partial \udfff\u2028text"
                    raise BackendFailure(RuntimeError("failure \ud800\u0085detail"), response, cycles)
                return response, cycles
        with self.temporary() as directory:
            code, output = self.run_cli(directory, [request(), request("last")], Partial())
            self.assertEqual(code, 1)
            records = [json.loads(line) for line in output.read_bytes().split(b"\n") if line]
            self.assertEqual([r["response"]["status"] for r in records], ["error", "ok"])
            self.assertEqual(records[0]["response"]["output_text"], "partial \udfff\u2028text")
            self.assertEqual(records[0]["response"]["error"]["message"], "failure \ud800\u0085detail")
            self.assertEqual(records[0]["response"]["output_token_ids"], [4])
            self.assertEqual(records[0]["cycles"][0]["committed_token_ids"], [4])
            self.assertEqual(records[1]["response"]["request_id"], "last")

    def test_cli_refuses_existing_output_and_duplicate_identifiers(self):
        from sdbench.worker import main
        with self.temporary() as directory:
            directory = Path(directory)
            _, output = self.run_cli(directory, [request()], Backend())
            original = output.read_bytes()
            args = ["--config", str(directory / "config.json"),
                    "--requests", str(directory / "requests.jsonl"), "--output", str(output)]
            with self.assertRaises(FileExistsError):
                main(args)
            self.assertEqual(output.read_bytes(), original)
            (directory / "requests.jsonl").write_text(
                (json.dumps(request()) + "\n") * 2, encoding="utf-8")
            args[-1] = str(directory / "duplicate-output.jsonl")
            with self.assertRaisesRegex(ValueError, "duplicate request_id"):
                main(args)
            self.assertFalse(Path(args[-1]).exists())

    def test_cli_invalid_request_identifier_does_not_drop_later_request(self):
        from sdbench.worker import main
        invalid = request()
        invalid["request_id"] = []
        handle = MagicMock()
        with patch("pathlib.Path.read_text", side_effect=[
            json.dumps(CONFIG), json.dumps(invalid) + "\n" + json.dumps(request())]), \
             patch("pathlib.Path.mkdir"), \
             patch("pathlib.Path.open") as opened, \
             patch("sdbench.worker.execute_requests", side_effect=lambda rs, cfg: execute_requests(
                 rs, cfg, lambda _: Backend())):
            opened.return_value.__enter__.return_value = handle
            self.assertEqual(main(["--config", "c", "--requests", "r", "--output", "o"]), 1)
        records = [json.loads(call.args[0]) for call in handle.write.call_args_list]
        self.assertEqual([r["response"]["status"] for r in records], ["error", "ok"])

    def test_success_embeds_request_and_validates_trace(self):
        result = list(execute_requests([request()], CONFIG, lambda _: Backend()))[0]
        self.assertEqual(result["response"]["status"], "ok")
        self.assertEqual(result["response"]["request"]["request_id"], "r1")
        self.assertEqual(result["response"]["metrics"]["committed_token_count"], 1)
        self.assertEqual(result["cycles"][0]["committed_token_ids"], [4])

    def test_load_failure_is_explicit_for_every_request(self):
        def fail(_):
            raise RuntimeError("cannot load")
        records = list(execute_requests([request(), request("r2")], CONFIG, fail))
        self.assertEqual(len(records), 2)
        self.assertTrue(all(r["response"]["status"] == "error" for r in records))
        self.assertEqual(records[0]["response"]["error"]["stage"], "load")

    def test_trace_mismatch_is_failure_without_repairing_tokens(self):
        class Bad(Backend):
            def generate(self, req):
                response, cycles = super().generate(req)
                response["output_token_ids"] = [9]
                return response, cycles
        result = list(execute_requests([request()], CONFIG, lambda _: Bad()))[0]
        self.assertEqual(result["response"]["status"], "error")
        self.assertEqual(result["response"]["output_token_ids"], [9])
        self.assertEqual(result["cycles"][0]["committed_token_ids"], [4])
        self.assertEqual(result["response"]["error"]["stage"], "validate")

    def test_invalid_request_does_not_load_model(self):
        loaded = []
        bad = request()
        bad["generation"]["temperature"] = 1.0
        records = list(execute_requests([bad], CONFIG, lambda _: loaded.append(True)))
        self.assertFalse(loaded)
        self.assertEqual(records[0]["response"]["error"]["stage"], "request")

    def test_exception_does_not_stop_later_request(self):
        class FailsOnce(Backend):
            def generate(self, req):
                if req["request_id"] == "r1":
                    raise ValueError("bad image")
                return super().generate(req)
        records = list(execute_requests([request(), request("r2")], CONFIG, lambda _: FailsOnce()))
        self.assertEqual([r["response"]["status"] for r in records], ["error", "ok"])

    def test_method_identity_mismatch_cannot_be_success(self):
        config = dict(CONFIG, method="vispec")
        result = list(execute_requests([request()], config, lambda _: Backend()))[0]
        self.assertEqual(result["response"]["status"], "error")
        self.assertIn("method", result["response"]["error"]["message"])

    def test_mid_decode_failure_preserves_committed_evidence(self):
        class Partial(Backend):
            def generate(self, req):
                response, cycles = super().generate(req)
                raise BackendFailure(RuntimeError("verification failed"), response, cycles)
        result = list(execute_requests([request()], CONFIG, lambda _: Partial()))[0]
        self.assertEqual(result["response"]["status"], "error")
        self.assertEqual(result["response"]["output_token_ids"], [4])
        self.assertEqual(result["cycles"][0]["committed_token_ids"], [4])

    def test_nonfinite_failure_is_serializable_and_next_request_runs(self):
        class InvalidTiming(Backend):
            def generate(self, req):
                response, cycles = super().generate(req)
                if req["request_id"] == "r1":
                    response["timings"]["model_seconds"] = float("nan")
                return response, cycles
        records = list(execute_requests([request(), request("r2")], CONFIG, lambda _: InvalidTiming()))
        json.dumps(records, allow_nan=False)
        self.assertEqual([r["response"]["status"] for r in records], ["error", "ok"])
        self.assertEqual(records[0]["response"]["output_token_ids"], [4])
        self.assertEqual(records[0]["response"]["timings"]["model_seconds"],
                         {"invalid_json_type": "float", "value": "nan"})


class WorkerIdleReleaseTest(unittest.TestCase):
    def test_cleanup_runs_after_generate_and_validate_before_each_yield(self):
        from sdbench.contracts import validate_response
        events, resources, loaded = [], [], []

        class Resource:
            pass

        class Releasing(Backend):
            def generate(self, req):
                resource = Resource()
                resource.cycle = resource
                resources.append(weakref.ref(resource))
                try:
                    return super().generate(req)
                finally:
                    events.append("generate_exit")

            def release_idle_resources(self):
                gc.collect()
                events.append("cleanup")

        def validate(*args, **kwargs):
            try:
                return validate_response(*args, **kwargs)
            finally:
                events.append("validate_exit")

        def factory(_):
            loaded.append(True)
            return Releasing()

        with patch("sdbench.worker.validate_response", side_effect=validate):
            records = execute_requests([request(), request("r2")], CONFIG, factory)
            for index in range(2):
                record = next(records)
                self.assertEqual(record["response"]["status"], "ok")
                self.assertEqual(events, ["generate_exit", "validate_exit", "cleanup"] * (index + 1))
                self.assertTrue(all(ref() is None for ref in resources))
            records.close()
        self.assertEqual(loaded, [True])

    def test_error_stack_and_raw_evidence_are_released_before_cleanup_finishes(self):
        for stage in ("generate", "validate"):
            with self.subTest(stage=stage):
                refs, cleaned = [], []

                class Resource:
                    def __deepcopy__(self, memo):
                        return self

                class Failing(Backend):
                    def generate(self, req):
                        resource = Resource()
                        resource.cycle = resource
                        refs.append(weakref.ref(resource))
                        response, cycles = super().generate(req)
                        response["temporary"] = resource
                        cycles[0]["temporary"] = resource
                        if stage == "generate":
                            try:
                                raise ValueError("original generation failure")
                            except ValueError as error:
                                raise BackendFailure(error, response, cycles) from error
                        return response, cycles

                    def release_idle_resources(self):
                        gc.collect()
                        cleaned.append(all(ref() is None for ref in refs))

                records = execute_requests([request()], CONFIG, lambda _: Failing())
                record = next(records)
                self.assertEqual(cleaned, [True], "raw evidence or an exception frame retained the resource")
                self.assertEqual(record["response"]["error"]["stage"], stage)
                self.assertEqual(record["response"]["output_token_ids"], [4])
                self.assertEqual(record["cycles"][0]["committed_token_ids"], [4])
                self.assertEqual(record["response"]["temporary"], {"invalid_json_type": "Resource"})
                self.assertEqual(record["cycles"][0]["temporary"], {"invalid_json_type": "Resource"})
                json.dumps(record, allow_nan=False)
                records.close()

    def test_cleanup_failure_never_publishes_success_and_preserves_prior_error(self):
        for fail_generate in (False, True):
            with self.subTest(fail_generate=fail_generate):
                class FailingCleanup(Backend):
                    def generate(self, req):
                        response, cycles = super().generate(req)
                        if fail_generate:
                            raise BackendFailure(ValueError("original failure"), response, cycles)
                        return response, cycles

                    def release_idle_resources(self):
                        raise RuntimeError("cleanup failed")

                record = next(execute_requests([request()], CONFIG, lambda _: FailingCleanup()))
                response = record["response"]
                self.assertEqual(response["status"], "error")
                self.assertEqual(response["stop_reason"], "error")
                self.assertEqual(response["output_token_ids"], [4])
                self.assertEqual(record["cycles"][0]["committed_token_ids"], [4])
                if fail_generate:
                    self.assertEqual(response["error"]["stage"], "generate")
                    self.assertEqual(response["error"]["message"], "original failure")
                    self.assertIn("cleanup_error", response)
                    cleanup_error = response["cleanup_error"]
                else:
                    cleanup_error = response["error"]
                self.assertEqual(cleanup_error["stage"], "cleanup")
                self.assertEqual(cleanup_error["type"], "RuntimeError")
                self.assertEqual(cleanup_error["message"], "cleanup failed")
                self.assertIn("release_idle_resources", cleanup_error["traceback"])
                self.assertGreaterEqual(response["timings"]["cleanup_seconds"], 0)
                self.assertGreaterEqual(response["timings"]["worker_seconds"],
                                        response["timings"]["cleanup_seconds"])
                json.dumps(record, allow_nan=False)

    def test_cleanup_time_is_separate_and_included_in_worker_time(self):
        for fail_generate in (False, True):
            with self.subTest(fail_generate=fail_generate):
                now = [100.0]

                class Timed(Backend):
                    def generate(self, req):
                        now[0] += 2.0
                        response, cycles = super().generate(req)
                        response["timings"]["model_seconds"] = 1.0
                        if fail_generate:
                            raise BackendFailure(ValueError("generation failed"), response, cycles)
                        return response, cycles

                    def release_idle_resources(self):
                        now[0] += 7.0

                with patch("sdbench.worker.time.perf_counter", side_effect=lambda: now[0]):
                    record = next(execute_requests([request()], CONFIG, lambda _: Timed()))
                self.assertEqual(record["response"]["timings"],
                                 {"model_seconds": 1.0, "cleanup_seconds": 7.0, "worker_seconds": 9.0})

    def test_invalid_timings_evidence_survives_cleanup_timing(self):
        class InvalidTiming(Backend):
            def generate(self, req):
                response, cycles = super().generate(req)
                response["timings"] = ["invalid timing container"]
                return response, cycles

            def release_idle_resources(self):
                pass

        record = next(execute_requests([request()], CONFIG, lambda _: InvalidTiming()))
        response = record["response"]
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["error"]["stage"], "validate")
        self.assertEqual(response.get("invalid_timings"), ["invalid timing container"])
        self.assertGreaterEqual(response["timings"]["cleanup_seconds"], 0)
        self.assertGreaterEqual(response["timings"]["worker_seconds"], response["timings"]["cleanup_seconds"])

    def test_invalid_request_does_not_cleanup_already_loaded_backend(self):
        cleanups = []

        class Releasing(Backend):
            def release_idle_resources(self):
                cleanups.append(True)

        invalid = request("invalid")
        invalid["generation"]["temperature"] = 1.0
        records = list(execute_requests([request(), invalid, request("r2")], CONFIG, lambda _: Releasing()))
        self.assertEqual([record["response"]["status"] for record in records], ["ok", "error", "ok"])
        self.assertEqual(cleanups, [True, True])

    def test_backend_without_hook_retains_existing_success_and_error_behavior(self):
        class FailsOnce(Backend):
            def generate(self, req):
                if req["request_id"] == "failed":
                    raise ValueError("failed")
                return super().generate(req)

        records = list(execute_requests([request(), request("failed")], CONFIG, lambda _: FailsOnce()))
        self.assertEqual([record["response"]["status"] for record in records], ["ok", "error"])
        self.assertIn("worker_seconds", records[0]["response"]["timings"])
        self.assertNotIn("cleanup_seconds", records[0]["response"]["timings"])
        # Failure time is retained even when the backend has no cleanup hook.
        self.assertEqual(set(records[1]["response"]["timings"]), {"worker_seconds"})
        self.assertGreaterEqual(records[1]["response"]["timings"]["worker_seconds"], 0)

    def test_gemma_releases_only_idle_resources_on_its_device_for_all_methods(self):
        from sdbench.backends.gemma import GemmaBackend
        self.assertTrue(hasattr(GemmaBackend, "release_idle_resources"))
        for method in ("ar", "eagle3", "dflash"):
            with self.subTest(method=method):
                events = []

                @contextmanager
                def device_context(device):
                    events.append(("enter", device))
                    try:
                        yield
                    finally:
                        events.append(("exit", device))

                backend = GemmaBackend.__new__(GemmaBackend)
                backend.config = {"method": method}
                backend.device = "cuda:3"
                backend.torch = SimpleNamespace(cuda=SimpleNamespace(
                    device=device_context, empty_cache=lambda: events.append("empty_cache")))
                target, proposer = object(), object()
                backend.target, backend.proposer = target, proposer
                with patch("sdbench.backends.gemma.gc.collect", side_effect=lambda: events.append("gc")):
                    backend.release_idle_resources()
                self.assertEqual(events, ["gc", ("enter", "cuda:3"), "empty_cache", ("exit", "cuda:3")])
                self.assertIs(backend.target, target)
                self.assertIs(backend.proposer, proposer)


if __name__ == "__main__":
    unittest.main()
