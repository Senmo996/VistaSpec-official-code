"""CPU checks for the real SWE Agent driver, without a model or GPU."""
from copy import deepcopy
import hashlib
import importlib
import inspect
import io
import json
import multiprocessing
import os
from pathlib import Path
import signal
import stat
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class DriverTest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.find_spec("scripts.stage1.run_swe_agent_smoke")
        self.assertIsNotNone(spec, "bounded SWE Agent driver must exist")
        self.driver = importlib.import_module("scripts.stage1.run_swe_agent_smoke")
        parent = ROOT / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="swe-driver-cpu-", dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)

    def fixture(self):
        driver = self.driver
        source = self.path / driver.SOURCE
        source.mkdir(parents=True)
        (source / "file.py").write_text("original\n")
        manifest = {
            "instance_id": driver.TASK_ID, "base_commit": driver.BASE_COMMIT,
            "files": [{"path": "file.py", "bytes": 9,
                       "sha256": hashlib.sha256(b"original\n").hexdigest()}],
        }
        (source.parent / "manifest.json").write_text(json.dumps(manifest))
        (source / "file.py").chmod(0o444)
        source.chmod(0o555)
        self.addCleanup(source.chmod, 0o755)
        requests = self.path / driver.REQUESTS
        requests.parent.mkdir(parents=True)
        request = {
            "request_id": "initial", "benchmark": "swe-bench-lite-dev",
            "task_id": driver.TASK_ID, "turn_id": 0,
            "messages": [{"role": "user", "content": "Fix the described issue."}],
            "generation": {"max_new_tokens": 128},
            "gold_patch": "NEVER_COPY_THIS",
        }
        requests.write_text(json.dumps(request) + "\n")
        config_path = self.path / (
            "outputs/experiments/smoke/decode-consistency/"
            "20261021-000000-gemma-decode-matrix/gemma-ar.config.json")
        config_path.parent.mkdir(parents=True)
        config_path.write_text(json.dumps({
            "backend": "gemma", "method": "ar", "model_id": "test-local",
            "target_path": "models/local", "target_revision": "fixed",
            "device": "cuda:0", "dtype": "bfloat16", "attention": "eager",
            "max_context_tokens": 4096,
        }))
        (config_path.parent / "summary.json").write_text(json.dumps({"status": "passed"}))
        for relative in (driver.PYTHON, driver.SWE_ENV / "bin/python",
                         Path("scripts/launch_job.sh"),
                         Path("docs/research/unified-sd-implementation-plan.md")):
            file = self.path / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("fixture")
        (self.path / "models/local").mkdir(parents=True)
        return source, source.parent / "manifest.json"

    def test_text_view_removes_one_terminal_resolved_eos_only_without_mutating_raw(self):
        records = []
        class Client:
            request_timeout = 17
            def send(self, request):
                return records[-1]
        class Tokenizer:
            calls = []
            def decode(self, tokens, **kwargs):
                self.calls.append((tokens, kwargs))
                return "|".join(map(str, tokens))
        tokenizer = Tokenizer()
        client = Client()
        view = self.driver.AssistantTextClient(client, tokenizer)
        for tokens, expected in (([7, 99, 8, 99], [7, 99, 8]),
                                 ([7, 99, 99], [7, 99]),
                                 ([7, 98], [7, 98]), ([], [])):
            raw = {"response": {"output_token_ids": tokens, "output_text": "raw<eos>",
                               "metadata": {"comparison": {
                                   "resolved_generation": {"eos_token_ids": [99]}}}},
                   "cycles": [{"committed_token_ids": tokens}]}
            records.append(raw)
            before = deepcopy(raw)
            rendered = view.send({})
            self.assertEqual(tokenizer.calls[-1], (expected, {"skip_special_tokens": False}))
            self.assertEqual(raw, before)
            self.assertEqual(rendered["cycles"], raw["cycles"])
            self.assertEqual(rendered["response"]["output_token_ids"], tokens)
            self.assertEqual(rendered["response"]["output_text"], "|".join(map(str, expected)))
        view.request_timeout = 2
        self.assertEqual(client.request_timeout, 2)
        self.assertEqual(view.request_timeout, 2)

    def test_missing_resolved_eos_is_an_error_not_a_guess(self):
        class Client:
            def send(self, request):
                return {"response": {"output_token_ids": [9], "output_text": "x"}}
        with self.assertRaises(ValueError):
            self.driver.AssistantTextClient(Client(), object()).send({})

    def test_tool_boundary_only_accepts_exact_bash_schema_and_preserves_observation(self):
        class Sandbox:
            calls = []
            def run(self, argv, **kwargs):
                self.calls.append((argv, kwargs))
                return {"argv": argv, "cwd": ".", "exit_code": 7, "timed_out": False,
                        "output": "actual stdout\n", "output_bytes": 14, "truncated": True,
                        "elapsed_seconds": 0.1,
                        "log_path": str(ROOT / "outputs/logs/other/smoke/tool.log")}
        sandbox = Sandbox()
        execute = self.driver.ToolExecutor(sandbox, root=ROOT)
        for action in ({}, {"action": "bash"}, {"action": "bash", "command": ""},
                       {"action": "bash", "command": "pwd", "cwd": "/host"},
                       {"action": "bash", "command": "pwd", "timeout": 300},
                       {"action": "other", "command": "pwd"},
                       {"action": "bash", "command": ["pwd"]}):
            with self.subTest(action=action), self.assertRaises(ValueError):
                execute(action, 10)
        self.assertEqual(sandbox.calls, [])
        result = execute({"action": "bash", "command": "printf actual"}, 2.5)
        self.assertEqual(sandbox.calls[0], (
            ["/bin/bash", "-c", "printf actual"],
            {"cwd": ".", "timeout_seconds": 2.5, "max_output_bytes": 8192}))
        visible = json.loads(result["content"])
        self.assertEqual(visible["output"], "actual stdout\n")
        self.assertEqual(visible["exit_code"], 7)
        self.assertTrue(visible["truncated"])
        self.assertEqual(visible["log_path"], "outputs/logs/other/smoke/tool.log")
        self.assertEqual(execute.actual_tool_calls, 1)
        execute({"action": "bash", "command": "pwd"}, 100)
        self.assertEqual(sandbox.calls[-1][1]["timeout_seconds"], 30)

    def test_verified_copy_is_writable_and_never_reuses_a_workspace(self):
        source, manifest = self.fixture()
        workspace = self.path / "copy/repo"
        evidence = self.driver.copy_verified_source(
            source, manifest, workspace,
            expected_manifest_sha256=self.driver.sha256_file(manifest))
        self.assertEqual(evidence["file_count"], 1)
        self.assertTrue(workspace.stat().st_mode & stat.S_IWUSR)
        self.assertTrue((workspace / "file.py").stat().st_mode & stat.S_IWUSR)
        self.assertFalse(source.stat().st_mode & stat.S_IWUSR)
        (workspace / "file.py").write_text("edited")
        self.assertEqual((source / "file.py").read_text(), "original\n")
        with self.assertRaises(FileExistsError):
            self.driver.copy_verified_source(source, manifest, workspace)

    def test_source_mismatch_fails_before_copy_or_model_launch(self):
        source, manifest = self.fixture()
        original = json.loads(manifest.read_text())
        for key, value in (("instance_id", "wrong"), ("base_commit", "wrong")):
            modified = {**original, key: value}
            manifest.write_text(json.dumps(modified))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.driver.copy_verified_source(source, manifest, self.path / "repo")
            self.assertFalse((self.path / "repo").exists())
        manifest.write_text(json.dumps(original))
        with self.assertRaises(ValueError):
            self.driver.copy_verified_source(source, manifest, self.path / "repo",
                                             expected_manifest_sha256="wrong")
        (source / "file.py").chmod(0o644)
        (source / "file.py").write_text("tampered\n")
        (source / "file.py").chmod(0o444)
        with self.assertRaises(ValueError):
            self.driver.copy_verified_source(source, manifest, self.path / "repo")

    def test_source_manifest_rejects_links_and_unlisted_files(self):
        source, manifest = self.fixture()
        source.chmod(0o755)
        (source / "extra").write_text("unlisted")
        source.chmod(0o555)
        with self.assertRaises(ValueError):
            self.driver.validate_source(source, manifest)
        source.chmod(0o755)
        (source / "extra").unlink()
        (source / "link").symlink_to("/etc/passwd")
        source.chmod(0o555)
        with self.assertRaises(ValueError):
            self.driver.validate_source(source, manifest)

    def test_prepare_freezes_budgets_inputs_and_launch_without_gpu_or_gold(self):
        self.fixture()
        with patch("subprocess.Popen", side_effect=AssertionError("no processes at prepare")):
            run_dir = self.driver.prepare(root=self.path)
        run = json.loads((run_dir / "run.json").read_text())
        config = json.loads((run_dir / "gemma-ar.config.json").read_text())
        self.assertEqual(run["mode"], "real_agent")
        self.assertEqual(run["run_type"], "smoke")
        self.assertEqual(run["budget"]["task_seconds"], 300)
        self.assertEqual(run["budget"]["max_turns"], 4)
        self.assertEqual(run["budget"]["max_new_tokens"], 32768)
        self.assertEqual(run["budget"]["total_seconds"], 600)
        self.assertEqual(run["budget"]["gpu_wait_seconds"], 60)
        self.assertEqual(run["budget"]["retries"], 0)
        self.assertEqual(config["max_context_tokens"], 65536)
        self.assertIs(config.get("enable_thinking"), True)
        self.assertEqual(run["gpu_uuid"], "GPU-fdfd67a7-e3ac-c30d-60dc-92a5a5878ea7")
        self.assertIn("final response", run["tool_instructions"])
        self.assertEqual(run["action_parsing_policy"]["name"], "single_action_after_gemma_thought_v4")
        self.assertEqual(run["gpu_uuid"], self.driver.GPU_UUID)
        self.assertEqual(run["minimum_free_mib"], 35000)
        self.assertFalse((self.path / run["workspace"]).exists())
        self.assertIn("scripts/launch_job.sh", (run_dir / "launch.sh").read_text())
        self.assertIn("envs/gemma/bin/python", (run_dir / "launch.sh").read_text())
        self.assertNotIn("NEVER_COPY_THIS", (run_dir / "initial-request.json").read_text())
        self.assertEqual(json.loads((run_dir / "initial-request.json").read_text())[
            "messages"], [{"role": "user", "content": "Fix the described issue."}])
        second = self.driver.prepare(root=self.path)
        self.assertNotEqual(run_dir, second)
        self.assertTrue((run_dir / "README.md").is_file())

    def test_native_tools_freezes_config_prompt_policy_and_validates_before_launch(self):
        self.assertIn("native_tools", inspect.signature(self.driver.prepare).parameters)
        self.fixture()
        for bad in (1, "true", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.driver.prepare(root=self.path, native_tools=bad)
        for field, replacement in (("native_tools", False), ("native_tools", 1),
                                   ("tool_instructions", "tampered"),
                                   ("action_parsing_policy", {"name": "tampered"})):
            run_dir = self.driver.prepare(root=self.path, native_tools=True)
            run = json.loads((run_dir / "run.json").read_text())
            self.assertIs(run["native_tools"], True)
            self.assertIs(run["config_snapshot"]["native_tool_protocol"], True)
            self.assertIn("native function call", run["tool_instructions"])
            self.assertNotIn("exactly one JSON", run["tool_instructions"])
            self.assertNotEqual(run["action_parsing_policy"], self.driver.ACTION_PARSING_POLICY)
            run[field] = replacement
            (run_dir / "run.json").write_text(json.dumps(run))
            with patch("builtins.print"), patch.object(self.driver, "copy_verified_source") as copy:
                self.assertEqual(self.driver.run_prepared(run_dir, root=self.path), 1)
            copy.assert_not_called()

    def test_native_tools_driver_supplies_schemas_to_warmup_and_agent(self):
        self.assertIn("native_tools", inspect.signature(self.driver.prepare).parameters)
        self.fixture()
        run_dir = self.driver.prepare(root=self.path, native_tools=True)
        requests, options = [], []
        class Client:
            command, worker_session, returncode = ["fixture"], "fixture", 0
            def __init__(self, **kwargs): self.request_timeout = kwargs["request_timeout"]
            def __enter__(self): return self
            def send(self, request): requests.append(deepcopy(request)); return {}
            def close(self, **kwargs): return 0
        def agent(*args, **kwargs):
            options.append(kwargs)
            return {"termination": "turn_limit"}
        with patch.dict(os.environ), patch("builtins.print"), patch.object(self.driver, "run_agent", side_effect=agent):
            self.driver.run_prepared(run_dir, root=self.path, client_factory=Client,
                tokenizer_loader=lambda _: object(), sandbox_factory=lambda *args: object(),
                gpu_wait=lambda *args: 70000)
        self.assertEqual(len(options), 1)
        self.assertIs(options[0]["native_tool_protocol"], True)
        schemas = options[0]["tool_schema_provider"]()
        self.assertEqual([s["function"]["name"] for s in schemas], ["bash", "finish"])
        self.assertEqual(requests[0]["tools"], schemas)
        self.assertEqual(requests[0]["generation"]["max_new_tokens"], 0)

    def test_native_tools_cli_requires_prepare(self):
        stderr = io.StringIO()
        with patch("sys.argv", ["run_swe_agent_smoke.py", "--run", "missing", "--native-tools"]), \
                patch("sys.stderr", stderr), self.assertRaises(SystemExit) as caught:
            self.driver.main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--native-tools is only supported with --prepare", stderr.getvalue())

    def test_explicit_mixed_config_preserves_source_snapshot_and_default_precision(self):
        self.fixture()
        self.assertIn("config_path", inspect.signature(self.driver.prepare).parameters)
        matrix = self.path / "outputs/experiments/smoke/decode-consistency"
        baseline = matrix / "20261021-000000-gemma-decode-matrix/gemma-ar.config.json"
        mixed = json.loads(baseline.read_text()) | {
            "dtype": "float16", "vision_dtype": "bfloat16",
        }
        chosen = matrix / "20261021-014215-gemma-fp16-vision-bf16-decode-matrix/gemma-ar.config.json"
        chosen.parent.mkdir()
        chosen.write_text(json.dumps(mixed))
        failed = matrix / "20261021-020000-gemma-decode-matrix/gemma-ar.config.json"
        failed.parent.mkdir()
        failed.write_text(json.dumps(mixed))
        (failed.parent / "summary.json").write_text(json.dumps({"status": "failed"}))
        run_dir = self.driver.prepare(root=self.path, config_path=chosen.relative_to(self.path))
        run = json.loads((run_dir / "run.json").read_text())
        snapshot = json.loads((run_dir / "gemma-ar.config.json").read_text())
        self.assertEqual(run["config_source"], str(chosen.relative_to(self.path)))
        self.assertEqual(run["config_source_sha256"], self.driver.sha256_file(chosen))
        self.assertEqual(snapshot, mixed | {"max_context_tokens": 65536, "enable_thinking": True})
        self.assertEqual(run["config_snapshot"], snapshot)
        self.assertEqual(run["budget"], self.driver.BUDGET)
        self.assertEqual(json.loads(chosen.read_text()), mixed)
        default_dir = self.driver.prepare(root=self.path)
        default_run = json.loads((default_dir / "run.json").read_text())
        self.assertEqual(default_run["config_source"], str(baseline.relative_to(self.path)))
        self.assertEqual(default_run["config_snapshot"]["dtype"], "bfloat16")

    def test_invalid_explicit_config_and_run_override_fail_before_creating_run(self):
        self.fixture()
        self.assertIn("config_path", inspect.signature(self.driver.prepare).parameters)
        candidate = self.path / "wrong.config.json"
        valid = {
            "backend": "gemma", "method": "ar", "model_id": "local",
            "target_path": "models/local", "dtype": "float16", "vision_dtype": "bfloat16",
        }
        for key, value in (("backend", "qwen"), ("method", "eagle3")):
            candidate.write_text(json.dumps(valid | {key: value}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Gemma AR"):
                self.driver.prepare(root=self.path, config_path=candidate)
            self.assertFalse((self.path / "outputs/experiments/smoke/swe-agent").exists())
        stderr = io.StringIO()
        with patch("sys.argv", ["run_swe_agent_smoke.py", "--run", "missing", "--config", "x"]), \
                patch("sys.stderr", stderr), \
                patch.object(self.driver, "run_prepared", side_effect=AssertionError("must not run")):
            with self.assertRaises(SystemExit) as caught:
                self.driver.main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--config is only supported with --prepare", stderr.getvalue())

    def test_workspace_diff_captures_edits_additions_deletions_without_following_links(self):
        base = self.path / "base"
        work = self.path / "work"
        base.mkdir()
        work.mkdir()
        (base / "edited").write_text("before\n")
        (work / "edited").write_text("after\n")
        (base / "removed").write_text("gone\n")
        (work / "added").write_text("new\n")
        (work / "escape").symlink_to("/etc/passwd")
        report = self.driver.capture_workspace_diff(base, work, self.path / "results")
        changes = json.loads((self.path / "results/workspace-changes.json").read_text())
        self.assertEqual({c["path"] for c in changes["changes"]},
                         {"edited", "removed", "added", "escape"})
        patch_text = (self.path / "results/workspace.patch").read_text()
        self.assertIn("-before\n+after\n", patch_text)
        self.assertIn("after", patch_text)
        self.assertNotIn("root:x:", patch_text)
        self.assertFalse(report["quality_evaluated"])

    def test_empty_thought_wrapper_preserves_raw_output_and_followup_history(self):
        from sdbench.agent import run_agent
        texts = ['<|channel>thought\n<channel|>```json\n{"action":"bash","command":"pwd"}\n```',
                 '{"action":"finish","answer":"Observed the repository."}']
        class Tokenizer:
            def decode(self, tokens, **kwargs):
                return texts[tokens[0]] if tokens else ""
        class Client:
            request_timeout = 30
            requests = []
            raws = []
            def send(self, request):
                self.requests.append(deepcopy(request))
                index = len(self.requests) - 1
                raw = {"response": {"output_token_ids": [index, 99],
                                    "output_text": texts[index] + "<eos>",
                                    "metadata": {"comparison": {
                                        "resolved_generation": {"eos_token_ids": [99]}}},
                                    "timings": {"worker_seconds": 0.1}},
                       "cycles": []}
                self.raws.append(raw)
                return raw
        class Sandbox:
            def run(self, argv, **kwargs):
                return {"argv": argv, "cwd": ".", "output": "/workspace\n",
                        "exit_code": 0, "timed_out": False, "truncated": False,
                        "output_bytes": 11, "elapsed_seconds": 0.01,
                        "log_path": str(ROOT / "outputs/logs/other/smoke/test.log")}
        request = {"request_id": "initial", "benchmark": "fixture", "task_id": "task",
                   "turn_id": 0, "messages": [{"role": "user", "content": "Inspect."}],
                   "generation": {"max_new_tokens": 512}}
        client = Client()
        executor = self.driver.ToolExecutor(Sandbox(), root=ROOT)
        summary = run_agent(self.driver.AssistantTextClient(client, Tokenizer()),
                            request, executor, self.driver.TOOL_INSTRUCTIONS,
                            directory=self.path, max_turns=4, max_seconds=300)
        self.assertEqual(summary["termination"], "finished")
        self.assertEqual(summary["parse_errors"], 0)
        self.assertEqual(client.requests[1]["messages"][-2]["content"], texts[0])
        self.assertEqual(json.loads(client.requests[1]["messages"][-1]["content"])[
            "output"], "/workspace\n")
        self.assertEqual(client.raws[0]["response"]["output_token_ids"], [0, 99])
        self.assertEqual(client.raws[0]["response"]["output_text"], texts[0] + "<eos>")
        saved = [json.loads(line) for line in (self.path / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(saved[1]["messages"][-2]["content"], texts[0])
        self.assertTrue(self.driver.engineering_acceptance(
            summary, actual_tool_calls=executor.actual_tool_calls,
            actual_followups=1, worker_exit_code=0, warmup_ok=True)["passed"])
        summary["parse_errors"] = 1
        self.assertFalse(self.driver.engineering_acceptance(
            summary, actual_tool_calls=1, actual_followups=1,
            worker_exit_code=0, warmup_ok=True)["passed"])

    def test_no_tool_or_model_error_never_passes_engineering_acceptance(self):
        summary = {"model_attempts": 2, "model_turns": 1, "parse_errors": 0,
                   "termination": "model_error"}
        result = self.driver.engineering_acceptance(
            summary, actual_tool_calls=0, actual_followups=0,
            worker_exit_code=0, warmup_ok=True)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["model_calls_ok"])
        self.assertFalse(result["checks"]["actual_tool_call"])
        self.assertFalse(result["checks"]["actual_observation_followup"])

    def test_signal_retains_partial_real_trajectory_and_closes_owned_worker(self):
        self.fixture()
        run_dir = self.driver.prepare(root=self.path)
        clients = []
        class Tokenizer:
            def decode(self, tokens, **kwargs):
                return '{"action":"bash","command":"pwd"}'
        class Client:
            returncode = None
            worker_session = "fake-session"
            command = ["fake-worker", "--stream"]
            def __init__(self, **kwargs):
                self.request_timeout = kwargs["request_timeout"]
                self.output = Path(kwargs["output_path"])
                self.requests = []
                self.closed = []
                clients.append(self)
            def __enter__(self):
                return self
            def send(self, request):
                self.requests.append(deepcopy(request))
                if len(self.requests) == 3:
                    signal.raise_signal(signal.SIGTERM)
                tokens = [] if len(self.requests) == 1 else [0, 99]
                record = {"response": {
                    "request_id": request["request_id"], "output_token_ids": tokens,
                    "output_text": '{"action":"bash","command":"pwd"}<eos>',
                    "timings": {"worker_seconds": 0.1},
                    "metadata": {"comparison": {
                        "resolved_generation": {"eos_token_ids": [99]}}}},
                    "cycles": []}
                with self.output.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                return record
            def close(self, *, graceful):
                self.closed.append(graceful)
                self.returncode = -15 if not graceful else 0
                return self.returncode
        class Sandbox:
            def __init__(self, workspace, environment, logs):
                self.logs = logs
            def run(self, argv, **kwargs):
                return {"argv": argv, "cwd": ".", "output": "/workspace\n",
                        "exit_code": 0, "timed_out": False, "truncated": False,
                        "output_bytes": 11, "elapsed_seconds": 0.01,
                        "log_path": str(self.logs / "fake.log")}
        with patch.dict(os.environ), patch("builtins.print"):
            code = self.driver.run_prepared(
                run_dir, root=self.path, client_factory=Client,
                tokenizer_loader=lambda _: Tokenizer(), sandbox_factory=Sandbox,
                gpu_wait=lambda *args: 40000)
        self.assertEqual(code, 1)
        self.assertEqual(len(clients), 1)
        self.assertEqual(clients[0].closed, [False])
        self.assertEqual(clients[0].requests[0]["generation"]["max_new_tokens"], 0)
        self.assertEqual(clients[0].requests[0]["messages"][0]["content"], "Ready.")
        self.assertEqual(len(clients[0].requests), 3)
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(summary["worker"]["exit_code"], -15)
        self.assertEqual(summary["actual_tool_calls"], 1)
        self.assertEqual(summary["actual_observation_followup_turns"], 0)
        self.assertEqual(summary["agent"]["model_attempts"], 2)
        self.assertEqual(summary["agent"]["model_turns"], 1)
        self.assertEqual(summary["agent"]["termination"], "interrupted")
        self.assertTrue((run_dir / "results/worker.jsonl").is_file())
        self.assertTrue((run_dir / "results/workspace.patch").is_file())
        requests = [json.loads(line) for line in (
            run_dir / "results/requests.jsonl").read_text().splitlines()]
        self.assertEqual(json.loads(requests[-1]["messages"][-1]["content"])["output"],
                         "/workspace\n")

    def test_final_workspace_diff_preserves_binary_and_missing_final_newline(self):
        base, work = self.path / "base", self.path / "work"
        base.mkdir()
        work.mkdir()
        (base / "text").write_bytes(b"old")
        (work / "text").write_bytes(b"new")
        (work / "binary").write_bytes(b"\0\xff")
        self.driver.capture_workspace_diff(base, work, self.path / "results")
        diff = (self.path / "results/workspace.patch").read_text()
        self.assertIn("\\ No newline at end of file", diff)
        changes = json.loads((self.path / "results/workspace-changes.json").read_text())
        binary = next(item for item in changes["changes"] if item["path"] == "binary")
        self.assertEqual(binary["after"]["content_base64"], "AP8=")

    def test_oversize_workspace_is_rejected_before_reading_all_bytes(self):
        base, work = self.path / "base", self.path / "work"
        base.mkdir()
        work.mkdir()
        with (work / "oversized").open("wb") as handle:
            handle.truncate(17 * 1024 * 1024)
        with self.assertRaisesRegex(ValueError, "byte"):
            self.driver.capture_workspace_diff(base, work, self.path / "results")
        self.assertTrue((work / "oversized").exists())

    def test_diff_scan_enforces_entry_limit_including_empty_directories(self):
        base, work = self.path / "base", self.path / "work"
        base.mkdir()
        work.mkdir()
        for index in range(4097):
            (work / str(index)).mkdir()
        with self.assertRaisesRegex(ValueError, "entr"):
            self.driver.capture_workspace_diff(base, work, self.path / "results")

    def test_slow_diff_child_is_killed_and_partial_artifacts_are_retained(self):
        self.assertTrue(hasattr(self.driver, "capture_workspace_diff_bounded"))
        base, work = self.path / "base", self.path / "work"
        base.mkdir()
        work.mkdir()
        results = self.path / "results"
        results.mkdir()
        def slow_diff(*args, **kwargs):
            (results / "workspace.patch").write_text("partial diff evidence\n")
            time.sleep(2)
            raise AssertionError("timed-out child must not finish")
        started = time.monotonic()
        previous = {child.pid for child in multiprocessing.active_children()}
        with patch.object(self.driver, "capture_workspace_diff", side_effect=slow_diff):
            report = self.driver.capture_workspace_diff_bounded(
                base, work, results, deadline=started + 0.05)
        self.assertLess(time.monotonic() - started, 0.2)
        self.assertEqual(report["status"], "timed_out")
        self.assertFalse(report["complete"])
        self.assertNotEqual(report["process_exit_code"], 0)
        self.assertEqual((results / "workspace.patch").read_text(), "partial diff evidence\n")
        self.assertEqual({child.pid for child in multiprocessing.active_children()}, previous)

    def _run_finalization_case(self, case):
        self.fixture()
        driver = self.driver
        small_budget = {
            "driver_seconds": 0.04, "total_seconds": 0.18,
            "finalization_seconds": 0.06, "summary_seconds": 0.03,
            "diff_seconds": 0.04, "diff_reap_seconds": 0.01,
            "worker_shutdown_seconds": 0.005,
        }
        clients = []
        texts = ['{"action":"bash","command":"pwd"}',
                 '{"action":"finish","answer":"Observed repository."}']
        class Tokenizer:
            def decode(self, tokens, **kwargs):
                return texts[tokens[0]] if tokens else ""
        class Client:
            command, worker_session, returncode = ["fake-worker"], "fake-session", None
            def __init__(self, **kwargs):
                self.request_timeout = kwargs["request_timeout"]
                self.shutdown_timeout = kwargs["shutdown_timeout"]
                self.output = Path(kwargs["output_path"])
                self.count = 0
                clients.append(self)
            def __enter__(self):
                return self
            def send(self, request):
                self.count += 1
                if case == "task_deadline" and self.count == 3:
                    time.sleep(2)
                tokens = [] if self.count == 1 else [self.count - 2, 99]
                record = {"response": {
                    "request_id": request["request_id"], "output_token_ids": tokens,
                    "output_text": "unchanged raw tokens", "timings": {"worker_seconds": 0.001},
                    "metadata": {"comparison": {"resolved_generation": {"eos_token_ids": [99]}}}},
                    "cycles": []}
                with self.output.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                return record
            def close(self, *, graceful):
                if case in {"close_deadline_reaped", "close_deadline_client_only"}:
                    self.returncode = -9
                    if case == "close_deadline_reaped":
                        self.process = SimpleNamespace(poll=lambda: self.returncode)
                    raise driver.FinalizationDeadline("close was interrupted after reaping")
                if case == "late_exit":
                    return None
                if case == "hard_watchdog":
                    # Run only in the isolated test process below. Even an
                    # uncooperative cleanup cannot swallow os._exit at 600s.
                    while True:
                        try:
                            time.sleep(2)
                        except BaseException:
                            pass
                self.returncode = 0 if graceful else -15
                return self.returncode
        class Sandbox:
            def __init__(self, workspace, environment, logs):
                self.workspace, self.logs = workspace, logs
            def run(self, argv, **kwargs):
                if case == "oversized":
                    with (self.workspace / "oversized").open("wb") as handle:
                        handle.truncate(17 * 1024 * 1024)
                return {"argv": argv, "cwd": ".", "output": "/workspace\n",
                        "exit_code": 0, "timed_out": False, "truncated": False,
                        "output_bytes": 11, "elapsed_seconds": 0.001,
                        "log_path": str(self.logs / "fake.log")}
        original_capture = driver.capture_workspace_diff
        def controlled_capture(*args, **kwargs):
            provisional = json.loads((Path(args[2]).parent / "summary.json").read_text())
            assert provisional["status"] == "failed"
            assert provisional["finalization"]["status"] == "incomplete"
            if case not in {"oversized", "late_exit"}:
                time.sleep(0.25)
            return original_capture(*args, **kwargs)
        original_jsonl = driver._jsonl
        def read_evidence(path):
            if case == "late_exit":
                clients[0].returncode = -9
            return original_jsonl(path)
        with patch.dict(driver.BUDGET, small_budget), patch.dict(os.environ), \
                patch("builtins.print"), \
                patch.object(driver, "_jsonl", side_effect=read_evidence), \
                patch.object(driver, "capture_workspace_diff", side_effect=controlled_capture):
            run_dir = driver.prepare(root=self.path)
            started = time.monotonic()
            code = driver.run_prepared(
                run_dir, root=self.path, client_factory=Client,
                tokenizer_loader=lambda _: Tokenizer(), sandbox_factory=Sandbox,
                gpu_wait=lambda *args: 40000)
            elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.17, f"direct run exceeded cleanup budget: {elapsed}")
        self.assertEqual(code, 1)
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["workspace_diff"]["complete"], case == "late_exit")
        self.assertIn(summary["workspace_diff"]["status"], {"failed", "timed_out", "completed"})
        if case in {"slow", "task_deadline"}:
            self.assertEqual(summary["workspace_diff"]["status"], "timed_out", summary["workspace_diff"])
        self.assertEqual(summary["worker"]["exit_code"], clients[0].returncode)
        run = json.loads((run_dir / "run.json").read_text())
        worker_status = json.loads((self.path / run["worker_status"]).read_text())
        self.assertEqual(worker_status["exit_code"], summary["worker"]["exit_code"])
        self.assertTrue((run_dir / "results/requests.jsonl").is_file())
        self.assertTrue((run_dir / "results/events.jsonl").is_file())
        self.assertIn("unchanged raw tokens", (run_dir / "results/worker.jsonl").read_text())
        self.assertTrue((self.path / json.loads((run_dir / "run.json").read_text())[
            "workspace"]).is_dir())
        return summary

    def test_direct_run_slow_diff_fails_within_budget_and_saves_evidence(self):
        self._run_finalization_case("slow")

    def test_direct_run_oversized_diff_fails_within_budget_and_saves_evidence(self):
        self._run_finalization_case("oversized")

    def test_task_stop_deadline_also_bounds_following_diff_cleanup(self):
        summary = self._run_finalization_case("task_deadline")
        self.assertEqual(summary["agent"]["termination"], "interrupted")

    def test_finalization_deadline_after_reaping_keeps_actual_worker_exit_code(self):
        summary = self._run_finalization_case("close_deadline_reaped")
        self.assertEqual(summary["worker"]["exit_code"], -9)

    def test_finalization_deadline_samples_client_returncode_without_process(self):
        summary = self._run_finalization_case("close_deadline_client_only")
        self.assertEqual(summary["worker"]["exit_code"], -9)

    def test_final_exit_code_atomically_refreshes_already_written_worker_status(self):
        summary = self._run_finalization_case("late_exit")
        self.assertEqual(summary["worker"]["exit_code"], -9)

    def test_total_watchdog_keeps_provisional_summary_when_cleanup_ignores_deadline(self):
        process = multiprocessing.get_context("fork").Process(
            target=self._run_finalization_case, args=("hard_watchdog",))
        started = time.monotonic()
        process.start()
        try:
            process.join(timeout=0.8)
            self.assertFalse(process.is_alive(), "direct run must enforce total deadline")
            self.assertEqual(process.exitcode, 124)
            self.assertLess(time.monotonic() - started, 0.7)
            summaries = list(self.path.glob("outputs/experiments/smoke/swe-agent/*/summary.json"))
            self.assertEqual(len(summaries), 1)
            summary = json.loads(summaries[0].read_text())
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["exit_code"], 124)
            self.assertEqual(summary["finalization"]["status"], "incomplete")
            results = summaries[0].parent / "results"
            self.assertTrue((results / "requests.jsonl").is_file())
            self.assertTrue((results / "events.jsonl").is_file())
            self.assertTrue((results / "worker.jsonl").is_file())
        finally:
            if process.is_alive():
                process.kill()
            process.join(timeout=0.2)


if __name__ == "__main__":
    unittest.main()
