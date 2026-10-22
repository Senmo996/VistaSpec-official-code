"""State-aware tools with synthetic images/actions only; no model generation."""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest

from sdbench.agent import run_agent
from sdbench.interlv_retrieval import ToolExecutor


class SyntheticIndex:
    def __init__(self, root):
        self.path = root / "image.bin"
        self.path.write_bytes(b"synthetic image payload")
        self.image_hashes = {0: hashlib.sha256(self.path.read_bytes()).hexdigest()}
        self.manifest = {"assets": {}}
        self.calls = []
        self.fail = False

    def image_path(self, row):
        return self.path

    def _search(self, query, *, deadline):
        self.calls.append(query)
        if self.fail:
            raise RuntimeError("synthetic retrieval failure")
        return [{"row_index": 0, "text": "synthetic entity"}]

    text_search = _search
    text_to_image_search = _search
    image_search = _search


class StatefulToolsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.index = SyntheticIndex(self.root)

    def module(self):
        self.assertTrue(Path("sdbench/interlv_agent.py").is_file(),
                        "state-aware InterLV tool module is missing")
        return importlib.import_module("sdbench.interlv_agent")

    def tools(self):
        return self.module().StatefulInterLVTools(ToolExecutor(self.index))

    @staticmethod
    def feedback_state(observation):
        return json.loads(observation["content"][-1]["text"])["tool_state"]

    def test_initial_prompt_exposes_no_image_action_or_example_handle(self):
        m = self.module()
        prompt = m.initial_instructions()
        self.assertNotIn("local_image_search", prompt)
        self.assertNotIn("kb_1", prompt)
        self.assertIn("local_text_search", prompt)
        self.assertIn("local_text_to_image_search", prompt)
        state = self.tools().tool_state()
        self.assertEqual(state["available_image_handles"], [])
        self.assertEqual(state["allowed_actions"],
                         ["local_text_search", "local_text_to_image_search", "finish"])

    def test_success_exposes_committed_handle_and_preserves_picture(self):
        tools = self.tools()
        result = tools({"action": "local_text_search", "query": "synthetic"}, 2)
        state = self.feedback_state(result)
        self.assertEqual(state["available_image_handles"], ["kb_1"])
        self.assertIn("local_image_search", state["allowed_actions"])
        self.assertEqual(sum(b["type"] == "image" for b in result["content"]), 1)
        self.assertEqual(tools.stats["successful_calls"], 1)
        again = tools({"action": "local_image_search", "image": "kb_1"}, 2)
        self.assertEqual(again["exit_code"], 0)
        self.assertEqual(self.feedback_state(again)["available_image_handles"], ["kb_1"])
        self.assertEqual(sum(b["type"] == "image" for b in again["content"]), 0)

    def test_invalid_handle_keeps_error_and_lists_current_legal_actions(self):
        tools = self.tools()
        result = tools({"action": "local_image_search", "image": "kb_999"}, 2)
        self.assertEqual(result["error_type"], "ValueError")
        self.assertEqual(result["exit_code"], 1)
        feedback = json.loads(result["content"][-1]["text"])
        self.assertIn("previously returned", feedback["error"]["message"])
        self.assertIn("local_text_search", feedback["recovery_guidance"])
        self.assertEqual(feedback["tool_state"]["available_image_handles"], [])
        self.assertEqual(self.index.calls, [])
        tools({"action": "local_text_search", "query": "synthetic"}, 2)
        result = tools({"action": "local_image_search", "image": "kb_999"}, 2)
        self.assertEqual(self.feedback_state(result)["available_image_handles"], ["kb_1"])
        self.assertEqual(len(self.index.calls), 1)

    def test_failed_retrieval_grants_no_handle_and_is_not_retried(self):
        tools = self.tools()
        self.index.fail = True
        result = tools({"action": "local_text_search", "query": "synthetic"}, 2)
        self.assertEqual(result["error_type"], "RuntimeError")
        self.assertEqual(len(self.index.calls), 1)
        self.assertEqual(self.feedback_state(result)["available_image_handles"], [])
        self.assertEqual(tools.stats["successful_calls"], 0)

    def test_terminal_resource_exclusion_is_preserved(self):
        self.index.manifest["assets"]["excluded_missing_images"] = [{"row_index": 0}]
        result = self.tools()({"action": "local_text_search", "query": "synthetic"}, 2)
        self.assertEqual(result["terminal_reason"], "asset_dependency_excluded")
        self.assertEqual(result["exit_code"], 1)
        self.assertIsInstance(result["content"], str)

    def test_agent_keeps_error_recovery_history_and_all_timings(self):
        m = self.module()
        actions = [
            {"action": "local_image_search", "image": "kb_999"},
            {"action": "local_text_search", "query": "synthetic"},
            {"action": "local_image_search", "image": "kb_1"},
            {"action": "finish", "answer": "synthetic result"},
        ]
        class Client:
            request_timeout = 5
            def __init__(self):
                self.requests = []
            def send(self, request):
                text = json.dumps(actions[len(self.requests)])
                self.requests.append(deepcopy(request))
                return {"response": {"output_text": text, "output_token_ids": [1],
                                     "timings": {"worker_seconds": 0.25}}, "cycles": []}
        client = Client()
        tools = self.tools()
        initial = {"request_id": "fixture", "benchmark": "synthetic", "task_id": "fixture",
                   "turn_id": 0, "messages": [{"role": "user", "content": "synthetic question"}],
                   "generation": {"max_new_tokens": 64}}
        result = run_agent(client, initial, tools, m.initial_instructions(),
                           directory=self.root / "trajectory", max_turns=7, max_seconds=10)
        self.assertEqual(result["tool_errors"], 1)
        self.assertEqual(result["tool_calls"], 3)
        self.assertEqual(result["model_turns"], 4)
        self.assertEqual(result["model_worker_seconds"], 1.0)
        self.assertGreaterEqual(result["tool_wall_seconds"], 0)
        self.assertEqual(result["termination"], "finished")
        self.assertNotIn("local_image_search", client.requests[0]["messages"][0]["content"])
        for previous, current in zip(client.requests, client.requests[1:]):
            self.assertEqual(current["messages"][:len(previous["messages"])], previous["messages"])
        events = [json.loads(line) for line in
                  (self.root / "trajectory/events.jsonl").read_text().splitlines()]
        evidence = m.recovery_evidence(events)
        self.assertEqual(evidence["observed_tool_errors"], 1)
        self.assertEqual(evidence["recovered_tool_errors"], 1)
        self.assertEqual(evidence["unrecovered_tool_errors"], 0)
        self.assertEqual(evidence["recovery_provenance"][0]["recovered_by_request_id"],
                         client.requests[1]["request_id"])

    def test_recovery_requires_a_later_successful_tool_call(self):
        m = self.module()
        events = [
            {"kind": "tool", "request_id": "0", "observation": {"exit_code": 0}},
            {"kind": "tool", "request_id": "1", "observation": {"error_type": "ValueError",
             "content": "Tool error: ValueError: image search requires a previously returned image handle"}},
            {"kind": "parse_error", "request_id": "2"},
            {"kind": "model", "request_id": "3"},
        ]
        evidence = m.recovery_evidence(events)
        self.assertEqual(evidence["unrecovered_tool_errors"], 1)
        self.assertEqual(evidence["unrecovered_parse_errors"], 1)
        events.append({"kind": "tool", "request_id": "3", "observation": {"exit_code": 0}})
        evidence = m.recovery_evidence(events)
        self.assertEqual(evidence["recovered_tool_errors"], 1)
        self.assertEqual(evidence["recovered_parse_errors"], 1)
        self.assertEqual(evidence["unrecovered_tool_errors"], 0)
        self.assertEqual(evidence["unrecovered_parse_errors"], 0)

    def test_infrastructure_errors_are_terminal_and_never_count_as_recovered_actions(self):
        m = self.module()
        for error in (MemoryError("resource failure"),
                      ValueError("indexed image changed after index validation")):
            events = [
                {"kind": "tool", "request_id": "0", "observation": {
                    "error_type": type(error).__name__, "exit_code": None,
                    "content": f"Tool error: {type(error).__name__}: {error}"}},
                {"kind": "tool", "request_id": "1", "observation": {"exit_code": 0}},
            ]
            evidence = m.recovery_evidence(events)
            self.assertEqual(evidence.get("nonrecoverable_tool_errors"), 1)
            self.assertEqual(evidence["recovered_tool_errors"], 0)

    def test_execution_failure_stops_agent_before_another_model_call(self):
        m = self.module()
        self.index.fail = True
        class Client:
            request_timeout = 5
            calls = 0
            def send(self, request):
                self.calls += 1
                return {"response": {"output_text": json.dumps({
                    "action": "local_text_search", "query": "synthetic"}),
                    "output_token_ids": [1], "timings": {}}, "cycles": []}
        client = Client()
        initial = {"request_id": "fixture", "benchmark": "synthetic", "task_id": "fixture",
                   "turn_id": 0, "messages": [{"role": "user", "content": "synthetic question"}],
                   "generation": {"max_new_tokens": 64}}
        result = run_agent(client, initial, self.tools(), m.initial_instructions(),
                           directory=self.root / "failure", max_turns=3, max_seconds=10)
        self.assertEqual(result["termination"], "tool_execution_failed")
        self.assertEqual(client.calls, 1)


if __name__ == "__main__":
    unittest.main()
