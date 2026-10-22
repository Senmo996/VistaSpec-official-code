"""CPU checks for actual observation feedback and bounded Agent trajectories."""
import json
from pathlib import Path
import tempfile
import unittest


class AgentLoop(unittest.TestCase):
    def test_unlimited_turns_finish_after_thirty_one_tool_calls(self):
        from sdbench.agent import run_agent
        class Client:
            request_timeout = 3600
            requests = []
            def send(self, request):
                self.requests.append(request)
                text = ('{"action":"bash","command":"pwd"}' if request['turn_id'] < 31
                        else '{"action":"finish","answer":"done"}')
                return {'response': {'output_text': text, 'output_token_ids': [1], 'timings': {}}, 'cycles': []}
        client = Client()
        with self.scratch() as directory:
            result = run_agent(client, self.request(), lambda *_: {'content': 'synthetic evidence'},
                'Use tools.', directory=directory, max_turns=None, max_seconds=3600)
        self.assertEqual(result['termination'], 'finished')
        self.assertEqual(result['tool_calls'], 31)
        self.assertEqual(result['model_turns'], 32)
        self.assertEqual([r['turn_id'] for r in client.requests], list(range(32)))
        self.assertEqual(client.request_timeout, 3600)

    def test_unlimited_parse_errors_advance_turn_ids_and_preserve_deadline(self):
        from sdbench.agent import run_agent
        from unittest.mock import patch
        clock, requests, timeouts = [0.0], [], []
        class Client:
            request_timeout = 3600
            def send(self, request):
                requests.append(request)
                timeouts.append(self.request_timeout)
                clock[0] += 100
                return {'response': {'output_text': 'not json', 'output_token_ids': [1], 'timings': {}}, 'cycles': []}
        client = Client()
        with self.scratch() as directory, patch('sdbench.agent.time.monotonic', side_effect=lambda: clock[0]):
            result = run_agent(client, self.request(), lambda *_: self.fail('invalid action executed'),
                'Use tools.', directory=directory, max_turns=None, max_seconds=3600)
        self.assertEqual(result['termination'], 'deadline')
        self.assertEqual(result['model_turns'], 36)
        self.assertEqual(result['parse_errors'], 35)
        self.assertEqual([r['turn_id'] for r in requests], list(range(36)))
        self.assertEqual(timeouts, list(range(3600, 0, -100)))
        self.assertEqual(client.request_timeout, 3600)

    def test_request_policy_allows_swe_150_seconds_but_times_out_interlv_at_120(self):
        from sdbench.agent import run_agent
        from sdbench.client import WorkerTimeoutError
        from unittest.mock import patch
        for benchmark, request_timeout, termination in (
                ('swe-bench-verified', 3600, 'finished'), ('interlv-level2', 120, 'model_error')):
            clock, timeouts = [0.0], []
            class Client:
                def send(self, request):
                    timeouts.append(self.request_timeout)
                    clock[0] += min(150, self.request_timeout)
                    if self.request_timeout < 150:
                        raise WorkerTimeoutError('synthetic request deadline')
                    return {'response': {'output_text': '{"action":"finish","answer":"done"}',
                        'output_token_ids': [1], 'timings': {}}, 'cycles': []}
            client = Client()
            client.request_timeout = request_timeout
            request = {**self.request(), 'benchmark': benchmark}
            with self.subTest(benchmark=benchmark), self.scratch() as directory, \
                    patch('sdbench.agent.time.monotonic', side_effect=lambda: clock[0]):
                result = run_agent(client, request, None, 'Use tools.', directory=directory,
                                   max_turns=None, max_seconds=3600)
                self.assertEqual(result['termination'], termination)
                self.assertEqual(result['task_wall_seconds'], min(150, request_timeout))
                self.assertEqual(timeouts, [request_timeout])
                self.assertEqual(client.request_timeout, request_timeout)
                if benchmark == 'interlv-level2':
                    self.assertEqual(result['error_type'], 'WorkerTimeoutError')

    def test_one_hour_deadline_clips_request_after_tool_and_restores_timeout(self):
        from sdbench.agent import run_agent
        from sdbench.client import WorkerTimeoutError
        from unittest.mock import patch
        clock, timeouts, tool_timeouts = [0.0], [], []
        class Client:
            request_timeout = 3600
            def send(self, request):
                timeouts.append(self.request_timeout)
                if len(timeouts) == 2:
                    clock[0] += self.request_timeout
                    raise WorkerTimeoutError('synthetic trajectory deadline')
                clock[0] += 150
                return {'response': {'output_text': '{"action":"bash","command":"pwd"}',
                    'output_token_ids': [1], 'timings': {}}, 'cycles': []}
        def execute(action, remaining):
            tool_timeouts.append(remaining)
            clock[0] += 3400
            return {'content': 'synthetic evidence'}
        client = Client()
        with self.scratch() as directory, patch('sdbench.agent.time.monotonic', side_effect=lambda: clock[0]):
            result = run_agent(client, self.request(), execute, 'Use tools.',
                directory=directory, max_turns=None, max_seconds=3600)
        self.assertEqual(result['termination'], 'deadline')
        self.assertEqual(result['task_wall_seconds'], 3600)
        self.assertEqual(timeouts, [3600, 50])
        self.assertEqual(tool_timeouts, [3450])
        self.assertEqual(client.request_timeout, 3600)

    def test_invalid_turn_and_time_budgets_are_rejected_before_artifacts(self):
        from sdbench.agent import run_agent
        cases = [(turns, 10) for turns in (0, 31, True, False, 1.0, '1', float('inf'))]
        cases += [(None, seconds) for seconds in (0, -1, 3601, True, False, '3600',
                                                        float('nan'), float('inf'), -float('inf'))]
        for turns, seconds in cases:
            with self.subTest(turns=turns, seconds=seconds), self.scratch() as directory:
                with self.assertRaises(ValueError):
                    run_agent(None, self.request(), None, 'Use tools.', directory=directory,
                              max_turns=turns, max_seconds=seconds)
                self.assertFalse(list(Path(directory).iterdir()))

    def test_attempt_request_prefix_keeps_persistent_worker_ids_distinct(self):
        from sdbench.agent import run_agent
        class Client:
            request_timeout = 20
            def send(self, request):
                self.request = request
                return {'response': {'output_text':'{"action":"finish","answer":"done"}',
                        'output_token_ids':[1], 'timings':{'worker_seconds':0.1}}, 'cycles':[]}
        ids=[]
        for prefix in (None, 'run:ar:attempt-1', 'run:ar:attempt-2'):
            client=Client()
            with self.scratch() as directory:
                result=run_agent(client,self.request(),lambda *a:None,'Use tools.',
                    directory=directory,max_turns=1,max_seconds=10,request_prefix=prefix)
            self.assertEqual(result['termination'],'finished')
            ids.append(client.request['request_id'])
        self.assertEqual(ids,['fixture:t:agent:0','run:ar:attempt-1:agent:0','run:ar:attempt-2:agent:0'])
        for prefix in ('', '  ', 1, 'bad\nline'):
            with self.scratch() as directory, self.assertRaisesRegex(ValueError,'request_prefix'):
                run_agent(Client(),self.request(),lambda *a:None,'Use tools.',directory=directory,
                          max_turns=1,max_seconds=10,request_prefix=prefix)

    def test_native_tools_accept_only_supported_names_aliases_and_expected_string_argument(self):
        from sdbench.agent import parse_action
        fields = {"bash": "command", "finish": "answer", "local_text_search": "query",
                  "local_text_to_image_search": "query", "local_image_search": "image"}
        literal = 'literal "quotes", braces {x}, backslash \\n and actual\nnewline'
        for name, key in fields.items():
            for prefix in ("", "action:"):
                for arguments in ("{" + key + ':<|"|>' + literal + '<|"|>}',
                                  json.dumps({key: literal})):
                    for suffix in ("", "<|tool_response>"):
                        raw = "<|tool_call>call:" + prefix + name + arguments + "<tool_call|>" + suffix
                        with self.subTest(name=name, prefix=prefix, arguments=arguments, suffix=suffix):
                            self.assertEqual(parse_action(raw, allow_native_tools=True),
                                             {"action": name, key: literal})

    def test_native_string_grammar_supports_quoted_or_unquoted_keys_and_both_string_forms(self):
        from sdbench.agent import NATIVE_TOOL_ARGUMENTS, parse_action
        literal = 'a "quote", backslash \\n, Unicode 雪, braces {x},\nsecond line'
        for name, key in NATIVE_TOOL_ARGUMENTS.items():
            for encoded_key in (key, json.dumps(key)):
                for encoded_value in (json.dumps(literal), '<|"|>' + literal + '<|"|>'):
                    for space in ("", " \n"):
                        arguments = "{" + space + encoded_key + space + ":" + space + encoded_value + space + "}"
                        for prefix in ("", "action:"):
                            raw = "<|tool_call>call:" + prefix + name + arguments + "<tool_call|>"
                            with self.subTest(name=name, key=encoded_key, value=encoded_value, space=space, prefix=prefix):
                                self.assertEqual(parse_action(raw, allow_native_tools=True),
                                                 {"action": name, key: literal})

    def test_native_unquoted_key_json_string_rejects_extra_keys_values_and_invalid_escapes(self):
        from sdbench.agent import parse_action
        for arguments in ('{query:"ok",query:"duplicate"}', '{query:"ok",extra:"x"}',
                          '{query:"ok" "another"}', '{query:"ok",}', '{query:1}',
                          '{query:null}', '{query:["x"]}', '{query:{}}', '{query:true}',
                          "{query:'single quoted'}", '{query:"bad\\q"}',
                          '{query:"literal\nnewline"}', '{other:"wrong key"}'):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                parse_action('<|tool_call>call:local_text_search' + arguments + '<tool_call|>',
                             allow_native_tools=True)

    def test_native_tools_reject_ambiguous_or_incomplete_calls(self):
        from sdbench.agent import parse_action
        good = '<|tool_call>call:bash{command:<|"|>pwd<|"|>}<tool_call|>'
        invalid = [
            good + good, good + " trailing prose", "prose " + good,
            good + "<|tool_response><|tool_response>", good + "<|tool_response>prose",
            good[:-len("<tool_call|>")], good + "<tool_call|>",
            good.replace("bash{", "unknown{"), good.replace("bash{", "action:unknown{"),
            good.replace("bash{", "action:action:bash{"),
            good.replace("command:", "answer:"),
            good.replace('pwd<|"|>', 'pwd<|"|>,extra:<|"|>x<|"|>'),
            good.replace('pwd<|"|>', 'pwd<|"|>extra<|"|>'),
            good.replace('pwd<|"|>', 'pwd'),
            good.replace('pwd', '<|tool_call>call:bash{command:x}'),
            good.replace('pwd', '<|tool_response>'),
            '<|tool_call>call:bash{"command":"pwd","extra":"x"}<tool_call|>',
            '<|tool_call>call:bash{"command":"pwd","command":"other"}<tool_call|>',
            '<|tool_call>call:bash{"command":1}<tool_call|>',
            '<|tool_call>call:bash{"command":null}<tool_call|>',
            '<|tool_call>call:bash{"command":["pwd"]}<tool_call|>',
            '<|tool_call>call:bash{}<tool_call|>',
            '<|tool_call>call:finish{answer:<|"|>  <|"|>}<tool_call|>',
            '```json\n' + good + '\n```',
        ]
        for raw in invalid:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_action(raw, allow_thinking=True, allow_native_tools=True)

    def test_native_tools_opt_in_preserves_strict_defaults_and_json_actions(self):
        from sdbench.agent import parse_action
        call = '<|tool_call>call:bash{command:<|"|>pwd<|"|>}<tool_call|>'
        for flags in ({}, {"allow_thinking": True}, {"allow_native_tools": False}):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                parse_action(call, **flags)
        for thinking in (False, True):
            for body in ('{"action":"bash","command":"pwd"}',
                         '```json\n{"action":"bash","command":"pwd"}\n```'):
                self.assertEqual(parse_action(body, allow_thinking=thinking, allow_native_tools=True),
                                 {"action": "bash", "command": "pwd"})

    def test_native_tools_accept_two_complete_thoughts_only_when_one_is_exactly_empty(self):
        from sdbench.agent import EMPTY_THOUGHT_PREFIX, parse_action
        call = '<|tool_call>call:action:bash{command:<|"|>pwd<|"|>}<tool_call|>'
        fake = '<|tool_call>call:bash{command:<|"|>false<|"|>}<tool_call|>'
        for thought in (EMPTY_THOUGHT_PREFIX, '<|channel>thought\n' + fake + '<channel|>',
                        '<|channel>thought\n \n<channel|>'):
            for prefix in (EMPTY_THOUGHT_PREFIX + thought, thought + EMPTY_THOUGHT_PREFIX):
                self.assertEqual(parse_action(prefix + call, allow_thinking=True, allow_native_tools=True),
                                 {"action": "bash", "command": "pwd"})
                with self.assertRaises(ValueError):
                    parse_action(prefix + '{"action":"bash","command":"pwd"}', allow_thinking=True)
        for raw in (EMPTY_THOUGHT_PREFIX * 3 + call,
                    '<|channel>thought\nnonempty<channel|>' * 2 + call,
                    '<|channel>thought\n <channel|>' * 2 + call,
                    EMPTY_THOUGHT_PREFIX + '<|channel>thought\n' + call,
                    '<|channel>thought\n' + EMPTY_THOUGHT_PREFIX + '<channel|>' + call,
                    '<|channel>thought\nreason<channel|>prose<channel|>more' + EMPTY_THOUGHT_PREFIX + call):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_action(raw, allow_thinking=True, allow_native_tools=True)
        with self.assertRaises(ValueError):
            parse_action(EMPTY_THOUGHT_PREFIX * 2 + call, allow_native_tools=True)

    def test_native_tool_flags_are_strict_booleans_before_side_effects(self):
        from sdbench.agent import parse_action, run_agent
        for flag in (None, 0, 1, "false", [], {}):
            with self.subTest(flag=flag), self.scratch() as directory:
                with self.assertRaisesRegex(ValueError, "allow_native_tools.*boolean"):
                    parse_action('{"action":"finish","answer":"done"}', allow_native_tools=flag)
                with self.assertRaisesRegex(ValueError, "allow_native_tools.*boolean"):
                    run_agent(None, self.request(), None, "Use tools.", directory=directory,
                              max_turns=1, max_seconds=10, allow_native_tools=flag)
                self.assertFalse(list(Path(directory).iterdir()))

    def test_native_tool_dispatch_retains_full_history_tokens_and_timing(self):
        from copy import deepcopy
        from sdbench.agent import EMPTY_THOUGHT_PREFIX, run_agent
        raw = EMPTY_THOUGHT_PREFIX * 2 + '<|tool_call>call:action:bash{command:<|"|>synthetic\ncommand<|"|>}<tool_call|><|tool_response>'
        finish = '<|channel>thought\nDone.<channel|><|tool_call>call:finish{answer:<|"|>done<|"|>}<tool_call|>'
        class Client:
            request_timeout = 20
            def __init__(self):
                self.requests = []
            def send(self, request):
                self.requests.append(deepcopy(request))
                return {"response": {"output_text": raw if len(self.requests) == 1 else finish,
                                     "output_token_ids": list(range(19)),
                                     "timings": {"worker_seconds": 1.5}}, "cycles": []}
        client, calls = Client(), []
        def execute(action, timeout):
            calls.append(action)
            return {"content": "synthetic observation", "exit_code": 0}
        with self.scratch() as directory:
            result = run_agent(client, self.request(), execute, "Use tools.", directory=directory,
                               max_turns=2, max_seconds=10, allow_thinking=True, allow_native_tools=True)
            self.assertEqual(calls, [{"action": "bash", "command": "synthetic\ncommand"}])
            self.assertEqual(result["termination"], "finished")
            self.assertIs(result["allow_native_tools"], True)
            self.assertEqual(result["generated_tokens"], 38)
            self.assertEqual(result["model_worker_seconds"], 3.0)
            self.assertEqual(client.requests[1]["messages"][-2]["content"], raw)
            archived = [json.loads(line) for line in (Path(directory) / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(archived, client.requests)

    def test_thinking_mode_parses_only_final_action_or_fence(self):
        from sdbench.agent import parse_action
        action = '{"action":"bash","command":"pwd"}'
        thought = '<|channel>thought\n{"action":"bash","command":"false"}\nInspect first.<channel|>'
        for body in (action, "```json\n" + action + "\n```"):
            with self.subTest(body=body):
                self.assertEqual(parse_action(thought + "\n" + body, allow_thinking=True),
                                 {"action": "bash", "command": "pwd"})
                self.assertEqual(parse_action(body, allow_thinking=True)["command"], "pwd")

    def test_thinking_mode_rejects_truncated_nested_multiple_and_unrelated_wrappers(self):
        from sdbench.agent import parse_action
        action = '{"action":"bash","command":"pwd"}'
        opened, closed = "<|channel>thought\n", "<channel|>"
        for body in (opened + action, opened + "reason" + closed,
                     opened + opened + "nested" + closed + closed + action,
                     opened + "one" + closed + opened + "two" + closed + action,
                     opened + "reason" + closed + action + action,
                     opened + "reason" + closed + "prose\n" + action,
                     "<|channel>analysis\nreason" + closed + action,
                     "prose\n" + opened + "reason" + closed + action,
                     opened + "reason" + closed + action + closed):
            with self.subTest(body=body), self.assertRaises(ValueError):
                parse_action(body, allow_thinking=True)

    def test_thinking_flags_are_strict_booleans_before_artifacts_or_tools(self):
        from sdbench.agent import parse_action, run_agent
        for flag in (None, 0, 1, "false", "true", [], {}):
            with self.subTest(flag=flag), self.scratch() as directory:
                with self.assertRaisesRegex(ValueError, "allow_thinking.*boolean"):
                    parse_action('{"action":"finish","answer":"done"}', allow_thinking=flag)
                with self.assertRaisesRegex(ValueError, "allow_thinking.*boolean"):
                    run_agent(None, self.request(), None, "Use tools.", directory=directory,
                              max_turns=1, max_seconds=10, allow_thinking=flag)
                self.assertFalse(list(Path(directory).iterdir()))

    def test_thinking_retains_full_history_and_counts_but_executes_only_final_action(self):
        from copy import deepcopy
        from sdbench.agent import run_agent
        outputs = [
            '<|channel>thought\n{"action":"bash","command":"false"}\nReason.<channel|>'
            '{"action":"bash","command":"pwd"}',
            '<|channel>thought\nWe have enough.<channel|>{"action":"finish","answer":"done"}',
        ]
        class Client:
            request_timeout = 20
            def __init__(self):
                self.requests = []
            def send(self, request):
                self.requests.append(deepcopy(request))
                return {"response": {"output_text": outputs[len(self.requests) - 1],
                                     "output_token_ids": list(range(17)),
                                     "timings": {"worker_seconds": 1.25}}, "cycles": []}
        client, calls = Client(), []
        def execute(action, timeout):
            calls.append(action)
            return {"content": "observed", "exit_code": 0}
        with self.scratch() as directory:
            result = run_agent(client, self.request(), execute, "Use tools.",
                               directory=directory, max_turns=2, max_seconds=10, allow_thinking=True)
            self.assertEqual(calls, [{"action": "bash", "command": "pwd"}])
            self.assertEqual(result["termination"], "finished")
            self.assertIs(result["allow_thinking"], True)
            self.assertEqual(result["generated_tokens"], 34)
            self.assertEqual(result["model_worker_seconds"], 2.5)
            self.assertEqual(client.requests[1]["messages"][-2]["content"], outputs[0])
            archived = [json.loads(line) for line in
                        (Path(directory) / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(archived, client.requests)

    def test_unclosed_thought_does_not_dispatch_and_feedback_permits_native_thinking(self):
        from sdbench.agent import run_agent
        class Client:
            request_timeout = 20
            def send(self, request):
                return {"response": {"output_text": '<|channel>thought\n{"action":"bash","command":"pwd"}',
                                     "output_token_ids": [1, 2, 3], "timings": {}}, "cycles": []}
        with self.scratch() as directory:
            result = run_agent(Client(), self.request(), lambda *_: self.fail("unclosed thought executed"),
                               "Use tools.", directory=directory, max_turns=1,
                               max_seconds=10, allow_thinking=True)
            self.assertEqual(result["parse_errors"], 1)
            self.assertEqual(result["tool_calls"], 0)
            self.assertEqual(result["generated_tokens"], 3)
            events = [json.loads(line) for line in (Path(directory) / "events.jsonl").read_text().splitlines()]
            self.assertIn("thinking", events[-1]["observation"])
            self.assertIn("close", events[-1]["observation"])

    def test_large_output_budget_allows_early_finish_without_padding(self):
        from sdbench.agent import run_agent
        class Client:
            request_timeout = 20
            def send(self, request):
                self.request = request
                return {"response": {"output_text": '{"action":"finish","answer":"done"}',
                                     "output_token_ids": [1], "timings": {}}, "cycles": []}
        request = self.request()
        request["generation"]["max_new_tokens"] = 32768
        client = Client()
        with self.scratch() as directory:
            result = run_agent(client, request, lambda *_: self.fail("finish must not invoke tools"),
                               "Use tools.", directory=directory, max_turns=1, max_seconds=10)
            self.assertEqual(client.request["generation"]["max_new_tokens"], 32768)
            self.assertEqual(result["termination"], "finished")
            self.assertEqual(result["generated_tokens"], 1)
            self.assertEqual(result["model_attempts"], 1)

    def test_output_over_budget_is_rejected_before_model_or_artifacts(self):
        from sdbench.agent import run_agent
        request = self.request()
        request["generation"]["max_new_tokens"] = 32769
        with self.scratch() as directory:
            with self.assertRaisesRegex(ValueError, "32768"):
                run_agent(None, request, None, "Use tools.", directory=directory,
                          max_turns=1, max_seconds=10)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_action_accepts_exact_empty_thought_prefix_with_json_or_existing_fence(self):
        from sdbench.agent import parse_action
        action = '{"action":"bash","command":"ls -R"}'
        for body in (action, "```json\n" + action + "\n```"):
            with self.subTest(body=body):
                try:
                    parsed = parse_action("<|channel>thought\n<channel|>" + body)
                except ValueError as error:
                    self.fail(f"exact empty thought wrapper must parse: {error}")
                self.assertEqual(parsed, {"action": "bash", "command": "ls -R"})

    def test_action_rejects_nonempty_thought_and_unrelated_prefixes(self):
        from sdbench.agent import parse_action
        action = '{"action":"bash","command":"ls -R"}'
        for prefix in ("<|channel>thought\nI should inspect the files.<channel|>",
                       "<|channel>thought\n \n<channel|>",
                       "Some explanation before the action:\n"):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                parse_action(prefix + action)

    def test_deadline_is_reported_for_model_timeout_and_last_tool(self):
        from sdbench.agent import run_agent
        from sdbench.client import WorkerTimeoutError
        from unittest.mock import patch
        for stage in ("model", "tool"):
            clock = [0.0]
            class Client:
                request_timeout = 20
                def send(self, request):
                    if stage == "model":
                        clock[0] = 1.0
                        raise WorkerTimeoutError("deadline reached")
                    return {"response": {"output_text": '{"action":"bash","command":"pwd"}',
                                         "output_token_ids": [1], "timings": {}}, "cycles": []}
            def execute(action, timeout):
                clock[0] = 1.0
                return {"content": "timeout", "exit_code": -9}
            with self.subTest(stage=stage), self.scratch() as directory, \
                    patch("sdbench.agent.time.monotonic", side_effect=lambda: clock[0]):
                result = run_agent(Client(), self.request(), execute, "Use tools.",
                                   directory=directory, max_turns=1, max_seconds=1)
                self.assertEqual(result["termination"], "deadline")

    def test_nonfinite_action_is_rejected_before_tool_dispatch(self):
        from sdbench.agent import parse_action
        for value in ["NaN", "Infinity", "-Infinity", "1e999"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_action('{"action":"bash","command":"pwd","extra":' + value + '}')

    def test_observation_is_fed_back_and_finish_does_not_call_tool(self):
        from sdbench.agent import run_agent
        class Client:
            request_timeout = 20
            requests = []
            def send(self, request):
                self.requests.append(request)
                text = ('{"action":"bash","command":"pwd"}' if len(self.requests) == 1
                        else '{"action":"finish","answer":"done"}')
                return {"response": {"output_text": text, "output_token_ids": [1],
                                     "timings": {"worker_seconds": 0.25}}, "cycles": []}
        client = Client()
        calls = []
        def execute(action, timeout):
            calls.append((action, timeout))
            return {"content": "actual tool observation", "exit_code": 0}
        with self.scratch() as directory:
            result = run_agent(client, self.request(), execute, "Use tools.",
                               directory=directory, max_turns=3, max_seconds=10)
            self.assertEqual(result["termination"], "finished")
            self.assertEqual(result["tool_calls"], 1)
            self.assertEqual(result["observation_followup_turns"], 1)
            self.assertEqual(len(calls), 1)
            self.assertLessEqual(calls[0][1], 10)
            self.assertEqual(client.requests[1]["messages"][-1]["content"], "actual tool observation")
            self.assertEqual(client.requests[1]["messages"][-2]["role"], "assistant")
            self.assertEqual(client.request_timeout, 20)
            self.assertEqual(result["model_worker_seconds"], 0.5)
            events = [json.loads(x) for x in (Path(directory) / "events.jsonl").read_text().splitlines()]
            self.assertEqual([e["kind"] for e in events], ["model", "tool", "model"])

    def test_bad_action_gets_feedback_but_is_not_executed_and_budget_stops(self):
        from sdbench.agent import run_agent
        class Client:
            request_timeout = 20
            def send(self, request):
                return {"response": {"output_text": "not json", "output_token_ids": [2],
                                     "timings": {}}, "cycles": []}
        def forbidden(*args):
            raise AssertionError("malformed output must not invoke a tool")
        with self.scratch() as directory:
            result = run_agent(Client(), self.request(), forbidden, "Use tools.",
                               directory=directory, max_turns=2, max_seconds=10)
            self.assertEqual(result["termination"], "turn_limit")
            self.assertEqual(result["parse_errors"], 2)
            self.assertEqual(result["tool_calls"], 0)
            self.assertIsNone(result["model_worker_seconds"])

    def test_model_failure_keeps_prior_request_and_tool_observation(self):
        from sdbench.agent import run_agent
        from sdbench.client import WorkerExitedError
        class Client:
            request_timeout = 20
            count = 0
            def send(self, request):
                self.count += 1
                if self.count == 2:
                    raise WorkerExitedError("worker stopped")
                return {"response": {"output_text": '{"action":"bash","command":"pwd"}',
                                     "output_token_ids": [1], "timings": {}}, "cycles": []}
        with self.scratch() as directory:
            result = run_agent(Client(), self.request(),
                               lambda action, timeout: {"content": "/workspace", "exit_code": 0},
                               "Use tools.", directory=directory, max_turns=3, max_seconds=10)
            self.assertEqual(result["termination"], "model_error")
            requests = [json.loads(x) for x in (Path(directory) / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[1]["messages"][-1]["content"], "/workspace")
            self.assertEqual(result["tool_calls"], 1)

    @staticmethod
    def request():
        return {"request_id": "initial", "benchmark": "fixture", "task_id": "t", "turn_id": 0,
                "messages": [{"role": "user", "content": "Inspect this repository."}],
                "generation": {"max_new_tokens": 64}}

    @staticmethod
    def scratch():
        parent = Path(__file__).resolve().parents[1] / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(prefix="agent-cpu-", dir=parent)


if __name__ == "__main__":
    unittest.main()
