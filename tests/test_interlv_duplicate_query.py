"""Duplicate successful read-only searches retain evidence without re-execution."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from sdbench.agent import run_agent
from sdbench.interlv_agent import StatefulInterLVTools, initial_instructions
from sdbench.interlv_retrieval import ToolExecutor
from tests.test_interlv_agent_tools import SyntheticIndex


class DuplicateQueryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.index = SyntheticIndex(self.root)
        self.tools = StatefulInterLVTools(ToolExecutor(self.index))
        self.action = {'action': 'local_text_search', 'query': 'synthetic'}

    def test_identical_success_reuses_text_and_handles_without_new_image(self):
        first = self.tools(self.action, 2)
        again = self.tools(deepcopy(self.action), 2)
        self.assertEqual(len(self.index.calls), 1)
        self.assertEqual(self.tools.stats['calls'], 1)
        self.assertEqual(self.tools.stats['duplicate_queries'], 1)
        self.assertTrue(again['duplicate_query'])
        self.assertEqual(again['exit_code'], 0)
        self.assertNotIn('error_type', again)
        self.assertEqual([p['type'] for p in again['content']], ['text', 'text'])
        first_row = json.loads(first['content'][0]['text'])['results'][0]
        again_row = json.loads(again['content'][0]['text'])['results'][0]
        self.assertEqual(first_row['image_handle'], again_row['image_handle'])
        self.assertTrue(again_row['image_already_in_history'])
        feedback = json.loads(again['content'][-1]['text'])
        self.assertIn('no new evidence', feedback['duplicate_query']['guidance'])
        self.assertEqual(feedback['tool_state']['available_image_handles'], ['kb_1'])

    def test_failed_call_can_be_retried_and_different_actions_are_executed(self):
        self.index.fail = True
        self.tools(self.action, 2)
        self.index.fail = False
        self.tools(self.action, 2)
        self.tools({'action': 'local_text_search', 'query': 'different'}, 2)
        self.tools({'action': 'local_text_to_image_search', 'query': 'different'}, 2)
        self.tools(self.action, 2)
        self.assertEqual(len(self.index.calls), 5)
        self.assertEqual(self.tools.stats['duplicate_queries'], 0)

    def test_cache_is_not_changed_by_caller_and_invalid_budget_is_not_bypassed(self):
        first = self.tools(self.action, 2)
        first['content'][0]['text'] = 'mutated by caller'
        again = self.tools(self.action, 2)
        self.assertNotEqual(again['content'][0]['text'], 'mutated by caller')
        failed = self.tools(self.action, 0)
        self.assertEqual(failed.get('error_type'), 'ValueError')
        self.assertEqual(self.tools.stats.get('duplicate_queries'), 1)

    def test_image_queries_are_reused_only_after_their_own_success(self):
        self.tools(self.action, 2)
        action = {'action': 'local_image_search', 'image': 'kb_1'}
        self.tools(action, 2)
        self.tools(action, 2)
        self.assertEqual(len(self.index.calls), 2)
        self.assertEqual(self.tools.stats['duplicate_queries'], 1)

    def test_agent_preserves_duplicate_output_and_all_decoder_measurements(self):
        actions = [self.action, self.action, {'action': 'finish', 'answer': 'done'}]
        class Client:
            request_timeout = 10
            requests = []
            def send(client, request):
                text = json.dumps(actions[len(client.requests)])
                client.requests.append(deepcopy(request))
                return {'response': {'output_text': text, 'output_token_ids': [1, 2],
                                     'timings': {'worker_seconds': .25}}, 'cycles': []}
        initial = {'request_id': 'fixture', 'benchmark': 'synthetic', 'task_id': 'fixture',
                   'turn_id': 0, 'messages': [{'role': 'user', 'content': 'question'}],
                   'generation': {'max_new_tokens': 64}}
        client = Client()
        result = run_agent(client, initial, self.tools, initial_instructions(),
                           directory=self.root / 'trajectory', max_turns=7, max_seconds=10)
        self.assertEqual(result['termination'], 'finished')
        self.assertEqual(result['tool_errors'], 0)
        self.assertEqual(result['tool_calls'], 2)
        self.assertEqual(result['model_turns'], 3)
        self.assertEqual(result['generated_tokens'], 6)
        self.assertEqual(result['model_worker_seconds'], .75)
        self.assertEqual(len(self.index.calls), 1)
        events = [json.loads(line) for line in (self.root / 'trajectory/events.jsonl').read_text().splitlines()]
        tool_events = [e for e in events if e['kind'] == 'tool']
        self.assertEqual(tool_events[0]['action'], tool_events[1]['action'])
        self.assertTrue(tool_events[1]['observation']['duplicate_query'])


if __name__ == '__main__':
    unittest.main()
