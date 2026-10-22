"""CPU native Agent protocol checks using synthetic output, never a model."""
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from sdbench.agent import THOUGHT_OPEN, THOUGHT_CLOSE, run_agent


def call(name="bash", key="command", value="synthetic"):
    return '<|tool_call>call:action:' + name + '{' + key + ':<|"|>' + value + '<|"|>}<tool_call|>'


class GemmaNativeAgentTest(unittest.TestCase):
    def helpers(self):
        self.assertIsNotNone(importlib.util.find_spec("sdbench.gemma_agent"),
                             "native Gemma Agent helpers are required")
        return importlib.import_module("sdbench.gemma_agent")

    @staticmethod
    def request():
        return {"request_id": "synthetic", "benchmark": "fixture", "task_id": "native", "turn_id": 0,
                "messages": [{"role": "user", "content": "Synthetic task."}],
                "generation": {"max_new_tokens": 64}}

    def scratch(self):
        directory = Path(os.environ.get("SDBENCH_TEST_TMP", "outputs/tmp/debug/20261021-231247-gemma-native-tool-core"))
        directory.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(dir=directory)

    def test_split_preserves_reasoning_and_literal_arguments(self):
        helper = self.helpers()
        reason = ' \nReason with {braces}, \\n and quoted "text".\n '
        value = 'literal "quotes", braces {}, backslash \\n and\nnewline'
        for raw, opened in ((THOUGHT_OPEN + reason + THOUGHT_CLOSE + call(value=value), False),
                            (reason + THOUGHT_CLOSE + call(value=value), True),
                            (THOUGHT_CLOSE + THOUGHT_OPEN + reason + THOUGHT_CLOSE + call(value=value), True),
                            (THOUGHT_OPEN + THOUGHT_CLOSE + THOUGHT_OPEN + reason + THOUGHT_CLOSE + call(value=value), False)):
            with self.subTest(opened=opened, raw=raw):
                action, reasoning = helper.split_response(raw, thought_open=opened)
                self.assertEqual(reasoning, reason)
                self.assertEqual(action, {"action": "bash", "command": value})
                message, same = helper.assistant_message(raw, "synthetic:0", thought_open=opened)
                self.assertEqual(same, action)
                self.assertEqual(message, {"role": "assistant", "content": "", "raw_content": raw,
                    "reasoning": reason, "tool_calls": [{"id": "synthetic:0", "type": "function",
                        "function": {"name": "bash", "arguments": {"command": value}}}]})

    def test_split_rejects_malformed_ambiguous_or_unclosed_channels(self):
        helper = self.helpers()
        for raw, opened in (("unclosed" + call(), True), (THOUGHT_OPEN + "nested" + THOUGHT_CLOSE + call(), True),
                            (THOUGHT_OPEN + "one" + THOUGHT_CLOSE + THOUGHT_OPEN + "two" + THOUGHT_CLOSE + call(), False),
                            (THOUGHT_CLOSE + call() + "junk", True), (THOUGHT_CLOSE + call() * 2, True),
                            ("prose" + call(), False), (call()[:-2], False),
                            ('{"action":"bash","command":"x","extra":"y"}', False),
                            ('{"action":"unknown","command":"x"}', False),
                            ('{"action":"bash","command":1}', False)):
            with self.subTest(raw=raw, opened=opened), self.assertRaises(ValueError):
                helper.split_response(raw, thought_open=opened)
        for flag in (None, 0, 1, "false"):
            with self.assertRaisesRegex(ValueError, "thought_open.*boolean"):
                helper.split_response(call(), thought_open=flag)
        with self.assertRaisesRegex(ValueError, "action_id"):
            helper.assistant_message(call(), "")

    def test_json_compatibility_still_rejects_duplicate_action_or_argument_keys(self):
        helper = self.helpers()
        for raw in ('{"action":"finish","action":"bash","command":"x"}',
                    '{"action":"bash","command":"one","command":"two"}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                helper.split_response(THOUGHT_OPEN + "Reason." + THOUGHT_CLOSE + raw)
        self.assertEqual(helper.split_response('{"action":"bash","command":"x"}'),
                         ({"action": "bash", "command": "x"}, ""))

    def test_schemas_cover_known_tools_without_mutation(self):
        from sdbench.agent import NATIVE_TOOL_ARGUMENTS
        helper = self.helpers()
        names = list(NATIVE_TOOL_ARGUMENTS)
        schemas = helper.tool_schemas(names)
        self.assertEqual(names, list(NATIVE_TOOL_ARGUMENTS))
        self.assertEqual([s["function"]["name"] for s in schemas], names)
        for schema in schemas:
            name = schema["function"]["name"]
            key = NATIVE_TOOL_ARGUMENTS[name]
            self.assertEqual(schema["type"], "function")
            self.assertEqual(schema["function"]["parameters"], {"type": "object",
                "properties": {key: {"type": "string"}}, "required": [key], "additionalProperties": False})
        schemas[0]["function"]["name"] = "mutated"
        self.assertEqual(helper.tool_schemas(["bash"])[0]["function"]["name"], "bash")
        for names in ("bash", ["unknown"], ["bash", "bash"], [None]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                helper.tool_schemas(names)

    def test_native_flags_and_provider_reject_before_sending(self):
        for kwargs, pattern in (({"native_tool_protocol": 1}, "boolean"),
                ({"native_tool_protocol": True}, "allow_thinking"),
                ({"native_tool_protocol": True, "allow_thinking": True}, "allow_native_tools"),
                ({"native_tool_protocol": True, "allow_thinking": True, "allow_native_tools": True}, "provider"),
                ({"native_tool_protocol": True, "allow_thinking": True, "allow_native_tools": True,
                  "tool_schema_provider": []}, "provider")):
            with self.scratch() as directory, self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, pattern):
                    run_agent(None, self.request(), None, "Synthetic instructions.", directory=directory,
                              max_turns=1, max_seconds=10, **kwargs)
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_native_two_turn_image_feedback_is_structured_and_raw_counts_unchanged(self):
        helper = self.helpers()
        raw = THOUGHT_OPEN + "Original full reasoning.\n " + THOUGHT_CLOSE + call("local_text_to_image_search", "query")
        finish = " Followup full reasoning.\n" + THOUGHT_CLOSE + call("finish", "answer", "synthetic completion")
        client = Client([(raw, ""), (finish, THOUGHT_OPEN)])
        observation = {"content": [{"type": "text", "text": "Synthetic evidence."},
                                   {"type": "image", "path": "synthetic-image.png"}]}
        observed_before = deepcopy(observation)
        calls, providers = [], []
        def execute(action, timeout):
            calls.append(deepcopy(action))
            return observation
        def provider():
            names = ["local_text_to_image_search", "finish"] + (["local_image_search"] if calls else [])
            providers.append(names)
            return helper.tool_schemas(names)
        with self.scratch() as directory:
            result = run_agent(client, self.request(), execute, "Synthetic native instructions.",
                directory=directory, max_turns=2, max_seconds=10, allow_thinking=True,
                allow_native_tools=True, native_tool_protocol=True, tool_schema_provider=provider)
            self.assertEqual(result["termination"], "finished")
            self.assertEqual(result["generated_tokens"], 38)
            self.assertEqual(result["model_worker_seconds"], 3.0)
            self.assertEqual(result["tool_calls"], 1)
            self.assertEqual(result["observation_followup_turns"], 1)
            self.assertEqual(len(providers), 2)
            self.assertEqual(client.requests[1]["tools"], helper.tool_schemas(providers[1]))
            assistant, tool = client.requests[1]["messages"][-2:]
            self.assertEqual(assistant["raw_content"], raw)
            self.assertEqual(assistant["content"], "")
            self.assertEqual(assistant["reasoning"], "Original full reasoning.\n ")
            self.assertEqual(tool["role"], "tool")
            self.assertEqual(tool["tool_call_id"], assistant["tool_calls"][0]["id"])
            self.assertEqual(tool["content"], observation["content"])
            self.assertEqual(observation, observed_before)
            self.assertEqual(calls, [{"action": "local_text_to_image_search", "query": "synthetic"}])
            archived = [json.loads(line) for line in (Path(directory) / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(archived, client.requests)

    def test_native_invalid_output_has_user_correction_and_no_tool_side_effects(self):
        helper = self.helpers()
        for raw, prefix in (("truncated" + call(), THOUGHT_OPEN), (call() * 2, ""),
                            (THOUGHT_OPEN + "nested" + THOUGHT_CLOSE + call(), THOUGHT_OPEN),
                            (call() + "junk", ""), (call(), None), (call(), "invented")):
            client = Client([(raw, prefix), (call("finish", "answer", "done"), "")])
            with self.scratch() as directory, self.subTest(raw=raw, prefix=prefix):
                result = run_agent(client, self.request(), lambda *_: self.fail("malformed dispatch"),
                    "Native instructions.", directory=directory, max_turns=2, max_seconds=10,
                    allow_thinking=True, allow_native_tools=True, native_tool_protocol=True,
                    tool_schema_provider=lambda: helper.tool_schemas(["bash", "finish"]))
                self.assertEqual(result["parse_errors"], 1)
                self.assertEqual(result["tool_calls"], 0)
                self.assertEqual(client.requests[1]["messages"][-2], {"role": "assistant", "content": raw})
                self.assertEqual(client.requests[1]["messages"][-1]["role"], "user")

    def test_native_invalid_schema_and_unavailable_action_never_dispatch(self):
        helper = self.helpers()
        malformed = helper.tool_schemas(["bash"])
        malformed[0]["function"]["parameters"]["required"] = []
        for schemas in (None, {}, "bash", [None], malformed, helper.tool_schemas(["bash"]) * 2):
            client = Client([(call(), "")])
            with self.scratch() as directory, self.subTest(schemas=schemas):
                with self.assertRaisesRegex(ValueError, "tools|schema"):
                    run_agent(client, self.request(), lambda *_: self.fail("invalid schema dispatch"),
                        "Native instructions.", directory=directory, max_turns=1, max_seconds=10,
                        allow_thinking=True, allow_native_tools=True, native_tool_protocol=True,
                        tool_schema_provider=lambda: schemas)
                self.assertEqual(client.requests, [])
        client = Client([(call("local_image_search", "image", "1"), "")])
        with self.scratch() as directory:
            result = run_agent(client, self.request(), lambda *_: self.fail("unavailable action dispatch"),
                "Native instructions.", directory=directory, max_turns=1, max_seconds=10,
                allow_thinking=True, allow_native_tools=True, native_tool_protocol=True,
                tool_schema_provider=lambda: helper.tool_schemas(["finish"]))
            self.assertEqual(result["parse_errors"], 1)
            self.assertEqual(result["tool_calls"], 0)


class Client:
    request_timeout = 20
    def __init__(self, outputs):
        self.outputs, self.requests = outputs, []
    def send(self, request):
        raw, prefix = self.outputs[len(self.requests)]
        self.requests.append(deepcopy(request))
        comparison = {} if prefix is None else {"assistant_generation_prefix": prefix}
        return {"response": {"output_text": raw, "output_token_ids": list(range(19)),
            "timings": {"worker_seconds": 1.5}, "metadata": {"comparison": comparison}}, "cycles": []}


if __name__ == "__main__":
    unittest.main()
