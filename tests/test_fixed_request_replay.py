"""Frozen request inputs must retain observations and enforce smoke bounds."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class FixedRequestsTest(unittest.TestCase):
    def test_native_tools_cli_preserves_requests_and_freezes_all_gemma_paths(self):
        for family in ("gemma", "all"):
            with self.subTest(family=family), self.temporary() as directory:
                root = Path(directory)
                request = {"request_id": "native", "benchmark": "fixture", "task_id": "a", "turn_id": 1,
                    "messages": [{"role": "user", "content": "Inspect."}],
                    "tools": [{"type": "function", "function": {"name": "finish", "parameters": {
                        "type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
                        "additionalProperties": False}}}],
                    "generation": {"max_new_tokens": 32768}}
                source = root / "source.jsonl"
                source.write_text(json.dumps(request) + "\n")
                run = self.prepare_fixture(root, ["--family", family, "--gemma-native-tools",
                    "--requests-jsonl", str(source), "--max-context-tokens", "65536"])
                self.assertIn("native-tools", run["run_tag"])
                self.assertEqual(run["budget"]["total_seconds"], 3600)
                self.assertEqual(run["budget"]["worker_seconds"], 600)
                gemma = [w for w in run["workers"] if w["name"].startswith("gemma")]
                self.assertEqual(len(gemma), 4)
                for worker in gemma:
                    self.assertIs(worker["config"]["native_tool_protocol"], True)
                    self.assertIs(worker["config"]["enable_thinking"], True)
                for worker in run["workers"]:
                    if worker["name"].startswith("qwen"):
                        self.assertNotIn("native_tool_protocol", worker["config"])
                archived = root / "outputs/experiments/smoke/decode-consistency" / run["run_tag"] / "requests.jsonl"
                from sdbench.contracts import validate_request
                self.assertEqual(json.loads(archived.read_text()), validate_request(request))

    def test_native_tools_cli_rejects_qwen_only_before_creating_archive(self):
        from scripts.decode import prepare_decode_smoke as script
        with self.temporary() as directory:
            root, stderr = Path(directory), io.StringIO()
            with patch.object(script, "ROOT", root), \
                    patch("sys.argv", ["prepare_decode_smoke.py", "--family", "qwen", "--gemma-native-tools"]), \
                    patch("sys.stderr", stderr), self.assertRaises(SystemExit) as error:
                script.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("only applies to --family gemma/all", stderr.getvalue())
            self.assertFalse(list(root.iterdir()))

    def test_native_tools_requires_valid_fixed_requests_before_creating_archive(self):
        from scripts.decode import prepare_decode_smoke as script
        from sdbench.gemma_agent import tool_schemas
        request = {"request_id": "native", "benchmark": "fixture", "task_id": "a", "turn_id": 0,
                   "messages": [{"role": "user", "content": "Inspect."}],
                   "generation": {"max_new_tokens": 32}}
        invalid = [None, request, {**request, "tools": []}, {**request, "tools": [{"type": "function"}]},
                   {**request, "tools": tool_schemas(["finish"]), "messages": [
                       *request["messages"], {"role": "tool", "name": "bash", "content": "orphan"}]}]
        for record in invalid:
            with self.subTest(record=record), self.temporary() as directory:
                root, stderr = Path(directory), io.StringIO()
                (root / "configs").mkdir()
                matrix = Path(__file__).resolve().parents[1] / "configs/decode-matrix.json"
                (root / "configs/decode-matrix.json").write_bytes(matrix.read_bytes())
                args = ["prepare_decode_smoke.py", "--family", "gemma", "--gemma-native-tools"]
                if record is not None:
                    source = root / "source.jsonl"
                    source.write_text(json.dumps(record) + "\n")
                    args += ["--requests-jsonl", str(source)]
                with patch.object(script, "ROOT", root), patch("sys.argv", args), \
                        patch("sys.stderr", stderr), patch("sys.stdout", io.StringIO()), \
                        patch.object(script.subprocess, "run") as git, self.assertRaises((SystemExit, ValueError)):
                    git.return_value.stdout = ""
                    script.main()
                self.assertFalse((root / "outputs").exists(), "invalid native inputs must not create artifacts")

    def test_thinking_cli_freezes_all_gemma_paths_without_altering_requests(self):
        for family in ("gemma", "all"):
            with self.subTest(family=family), self.temporary() as directory:
                root = Path(directory)
                request = {"request_id": "thought", "benchmark": "fixture", "task_id": "a", "turn_id": 1,
                           "messages": [{"role": "user", "content": "Inspect."},
                                        {"role": "assistant", "content": '<|channel>thought\nPrior reasoning.<channel|>{"action":"bash","command":"pwd"}'},
                                        {"role": "tool", "name": "bash", "content": "/workspace"}],
                           "generation": {"max_new_tokens": 32768}}
                source = root / "source.jsonl"
                source.write_text(json.dumps(request) + "\n")
                run = self.prepare_fixture(root, ["--family", family, "--gemma-thinking",
                    "--requests-jsonl", str(source), "--max-context-tokens", "65536"])
                self.assertEqual(run["budget"]["total_seconds"], 3600)
                self.assertEqual(run["budget"]["worker_seconds"], 600)
                gemma = [w for w in run["workers"] if w["name"].startswith("gemma")]
                self.assertEqual(len(gemma), 4)
                for worker in gemma:
                    self.assertIs(worker["config"]["enable_thinking"], True)
                for worker in run["workers"]:
                    if worker["name"].startswith("qwen"):
                        self.assertNotIn("enable_thinking", worker["config"])
                archived = root / "outputs/experiments/smoke/decode-consistency" / run["run_tag"] / "requests.jsonl"
                self.assertEqual(json.loads(archived.read_text())["messages"], request["messages"])

    def test_thinking_budget_caps_never_expand_existing_limits(self):
        for thinking in (False, True):
            for total, worker in ((1200, 120), (8000, 900)):
                with self.subTest(thinking=thinking, total=total, worker=worker), self.temporary() as directory:
                    budget = {"total_seconds": total, "worker_seconds": worker, "gpu_wait_seconds": 90}
                    arguments = ["--family", "gemma"] + (["--gemma-thinking"] if thinking else [])
                    run = self.prepare_fixture(Path(directory), arguments, budget=budget)
                    expected = {**budget, "total_seconds": min(total, 3600),
                                "worker_seconds": min(worker, 600)} if thinking else budget
                    self.assertEqual(run["budget"], expected)

    def test_thinking_cli_rejects_qwen_only_before_creating_archive(self):
        from scripts.decode import prepare_decode_smoke as script
        with self.temporary() as directory:
            root, stderr = Path(directory), io.StringIO()
            with patch.object(script, "ROOT", root), \
                    patch("sys.argv", ["prepare_decode_smoke.py", "--family", "qwen", "--gemma-thinking"]), \
                    patch("sys.stderr", stderr), self.assertRaises(SystemExit) as error:
                script.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("only applies to --family gemma/all", stderr.getvalue())
            self.assertFalse(list(root.iterdir()))

    def temporary(self):
        parent = Path(__file__).resolve().parents[1] / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(dir=parent, prefix="fixed-requests-test-")

    def test_preserves_full_observations_and_records_source_digest(self):
        from scripts.decode.prepare_decode_smoke import load_fixed_requests
        request = {"request_id": "task:2", "benchmark": "swe-bench-lite-dev",
                   "task_id": "task", "turn_id": 2,
                   "messages": [{"role": "user", "content": "Fix the issue."},
                                {"role": "assistant", "content": '{"action":"bash","command":"ls"}'},
                                {"role": "tool", "name": "bash", "content": "actual file.py\n"}],
                   "generation": {"max_new_tokens": 512}}
        with self.temporary() as directory:
            path = Path(directory) / "requests.jsonl"
            path.write_text(json.dumps(request) + "\n")
            records, source = load_fixed_requests(path)
            self.assertEqual(records[0]["messages"], request["messages"])
            self.assertEqual(records[0]["generation"]["max_new_tokens"], 512)
            self.assertEqual(source["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(source["path"], str(path.resolve()))
            self.assertFalse(source["tools_executed"])

    def test_rejects_empty_duplicate_malformed_and_oversized_replay(self):
        from scripts.decode.prepare_decode_smoke import load_fixed_requests
        request = {"request_id": "a", "benchmark": "fixture", "task_id": "a", "turn_id": 0,
                   "messages": [{"role": "user", "content": "x"}],
                   "generation": {"max_new_tokens": 32}}
        cases = ["", "{invalid}\n", "\n".join([json.dumps(request)] * 2),
                 "\n".join(json.dumps({**request, "request_id": str(i)}) for i in range(9)),
                 json.dumps({**request, "generation": {"max_new_tokens": 32769}})]
        with self.temporary() as directory:
            path = Path(directory) / "requests.jsonl"
            for body in cases:
                with self.subTest(body=body[:50]):
                    path.write_text(body)
                    with self.assertRaises(ValueError):
                        load_fixed_requests(path)

    def test_unicode_line_separator_preserved_and_unpaired_surrogate_rejected(self):
        from scripts.decode.prepare_decode_smoke import load_fixed_requests
        request = {"request_id": "unicode", "benchmark": "fixture", "task_id": "a", "turn_id": 0,
                   "messages": [{"role": "user", "content": "before\u2028after"}],
                   "generation": {"max_new_tokens": 32}}
        with self.temporary() as directory:
            path = Path(directory) / "requests.jsonl"
            path.write_text(json.dumps(request, ensure_ascii=False) + "\n", encoding="utf-8")
            records, _ = load_fixed_requests(path)
            self.assertEqual(records[0]["messages"], request["messages"])
            request["messages"][0]["content"] = "\ud800"
            path.write_text(json.dumps(request) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_fixed_requests(path)

    def prepare_fixture(self, root, arguments, *, budget=None):
        from scripts.decode import prepare_decode_smoke as script
        matrix_path = Path(__file__).resolve().parents[1] / "configs/decode-matrix.json"
        matrix = json.loads(matrix_path.read_text())
        if budget is not None:
            matrix["budget"] = budget
        (root / "configs").mkdir()
        (root / "configs/decode-matrix.json").write_text(json.dumps(matrix))
        stream = io.StringIO()
        with patch.object(script, "ROOT", root), \
                patch("sys.argv", ["prepare_decode_smoke.py", *arguments]), \
                patch.object(script.subprocess, "run") as git, \
                patch("sys.stdout", stream):
            git.return_value.stdout = ""
            script.main()
        output = json.loads(stream.getvalue())
        return json.loads((root / output["run_dir"] / "run.json").read_text())

    def test_fp32_cli_applies_same_precision_and_memory_to_all_gemma_paths(self):
        for family, vision in (("gemma", "bfloat16"), ("all", "bfloat16"), ("gemma", "float32")):
            with self.subTest(family=family, vision=vision), self.temporary() as directory:
                run = self.prepare_fixture(Path(directory), ["--family", family, "--gemma-dtype", "float32",
                    "--gemma-vision-dtype", vision, "--max-context-tokens", "8192"])
                self.assertIn("gemma-fp32", run["run_tag"])
                self.assertEqual("vision-bf16" in run["run_tag"], vision == "bfloat16")
                gemma = [worker for worker in run["workers"] if worker["name"].startswith("gemma")]
                self.assertEqual({w["name"] for w in gemma},
                                 {"gemma-native", "gemma-ar", "gemma-eagle3", "gemma-dflash"})
                for worker in gemma:
                    self.assertEqual(worker["config"]["dtype"], "float32")
                    self.assertEqual(worker["config"]["vision_dtype"], vision)
                    self.assertEqual(worker["config"]["max_context_tokens"], 8192)
                    self.assertEqual(worker["min_free_mib"], 65000)
                for worker in run["workers"]:
                    if worker["name"].startswith("qwen"):
                        self.assertEqual(worker["config"]["dtype"], "float32")
                        self.assertEqual(worker["min_free_mib"], 65000)
                self.assertEqual(run["precision_scope"]["gemma"], "float32")
                self.assertEqual(run["precision_scope"]["gemma_vision"], vision)

    def test_large_agent_request_budget_is_preserved_in_all_gemma_replay_paths(self):
        request = {"request_id": "large", "benchmark": "fixture", "task_id": "a", "turn_id": 0,
                   "messages": [{"role": "user", "content": "Synthetic input."}],
                   "generation": {"max_new_tokens": 32768}}
        with self.temporary() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text(json.dumps(request) + "\n")
            run = self.prepare_fixture(root, ["--family", "gemma", "--requests-jsonl", str(source),
                                             "--max-context-tokens", "65536"])
            self.assertEqual(run["max_new_tokens_per_request"], 32768)
            for worker in run["workers"]:
                self.assertEqual(worker["config"]["max_context_tokens"], 65536)
            archived = root / "outputs/experiments/smoke/decode-consistency" / run["run_tag"] / "requests.jsonl"
            self.assertEqual(json.loads(archived.read_text())["generation"]["max_new_tokens"], 32768)

    def test_default_cli_uses_verified_precision_and_user_selected_gpu(self):
        for family, count in (("gemma", 4), ("qwen", 6), ("all", 10)):
            with self.subTest(family=family), self.temporary() as directory:
                run = self.prepare_fixture(Path(directory), ["--family", family])
                self.assertEqual(run["gpu_uuid"], "GPU-fdfd67a7-e3ac-c30d-60dc-92a5a5878ea7")
                self.assertEqual(len(run["workers"]), count)
                for worker in run["workers"]:
                    self.assertEqual(worker["config"]["dtype"], "float32")
                    self.assertEqual(worker["min_free_mib"], 65000)
                    if worker["name"].startswith("gemma"):
                        self.assertEqual(worker["config"]["vision_dtype"], "bfloat16")
                        self.assertIs(worker["config"].get("enable_thinking", False), False)
                self.assertIn("fp32", run["run_tag"])
                self.assertNotIn("fp32-fp32", run["run_tag"])
                self.assertEqual(run["request_count"], 3)
                self.assertEqual(run["max_new_tokens_per_request"], 32)
                self.assertEqual(run["precision_scope"]["qwen"],
                                 None if family == "gemma" else "float32")
                self.assertEqual(run["precision_scope"]["gemma"],
                                 None if family == "qwen" else "float32")

    def test_base_matrix_records_verified_precision_and_memory(self):
        path = Path(__file__).resolve().parents[1] / "configs/decode-matrix.json"
        for worker in json.loads(path.read_text())["workers"]:
            self.assertEqual(worker["config"]["dtype"], "float32")
            self.assertEqual(worker["min_free_mib"], 65000)
            if worker["name"].startswith("gemma"):
                self.assertEqual(worker["config"]["vision_dtype"], "bfloat16")

    def test_qwen_pixel_budget_matches_agent_across_all_replay_paths(self):
        for family, pixels in (("qwen", 131072), ("all", 131072), ("qwen", 262144)):
            with self.subTest(family=family, pixels=pixels), self.temporary() as directory:
                run = self.prepare_fixture(Path(directory), ["--family", family,
                    "--qwen-max-pixels", str(pixels), "--max-context-tokens", "8192"])
                qwen = [w for w in run["workers"] if w["name"].startswith("qwen")]
                self.assertEqual(len(qwen), 6)
                for worker in qwen:
                    self.assertEqual(worker["config"]["max_pixels"], pixels)
                    self.assertEqual(worker["config"]["max_context_tokens"], 8192)

    def test_explicit_diagnostic_precision_and_gpu_override_defaults(self):
        with self.temporary() as directory:
            run = self.prepare_fixture(Path(directory), ["--family", "all",
                "--qwen-dtype", "bfloat16", "--gemma-dtype", "float16",
                "--gpu", "GPU-explicit-diagnostic"])
            self.assertEqual(run["gpu_uuid"], "GPU-explicit-diagnostic")
            for worker in run["workers"]:
                if worker["name"].startswith("gemma"):
                    self.assertEqual(worker["config"]["dtype"], "float16")
                    self.assertEqual(worker["config"]["vision_dtype"], "bfloat16")
                    self.assertEqual(worker["min_free_mib"], 36000)
                else:
                    self.assertEqual(worker["config"]["dtype"], "bfloat16")
                    self.assertEqual(worker["min_free_mib"], 24000)
            self.assertEqual(run["precision_scope"]["gemma_vision"], "bfloat16")
            self.assertEqual(run["precision_scope"]["qwen"], "bfloat16")

    def test_invalid_gemma_precision_cli_is_rejected_before_creating_archive(self):
        from scripts.decode import prepare_decode_smoke as script
        for arguments in (["--gemma-dtype", "float64"],
                          ["--gemma-dtype", "float32", "--gemma-vision-dtype", "float16"],
                          ["--family", "qwen", "--gemma-dtype", "float32"],
                          ["--family", "qwen", "--gemma-dtype", "bfloat16"],
                          ["--family", "gemma", "--qwen-max-pixels", "131072"],
                          ["--qwen-max-pixels", "-1"],
                          ["--family", "gemma", "--qwen-dtype", "bfloat16"]):
            with self.subTest(arguments=arguments), self.temporary() as directory:
                root = Path(directory)
                with patch.object(script, "ROOT", root), \
                        patch("sys.argv", ["prepare_decode_smoke.py", *arguments]), \
                        patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as error:
                    script.main()
                self.assertEqual(error.exception.code, 2)
                self.assertFalse(list(root.iterdir()))


if __name__ == "__main__":
    unittest.main()
