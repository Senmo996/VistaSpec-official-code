"""Qwen3.5 task prompts and the action paths they drive, using CPU-only episodes."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sdbench import osworld_replay, sokoban_agent, stage2_balrog
from sdbench.multimodal_stage2 import ACTION_LINE_INSTRUCTION, action_value, parse_plain_action
from scripts.method import qwen35_main
from tests.test_stage2_balrog import FakeGame


class TaskPrompts(unittest.TestCase):
    def test_marked_final_line_needs_one_complete_terminal_command(self):
        for reply in ('left', '<|FINAL|>left<|END|>', 'Possible directions: up or down.\n<|FINAL|>Left<|END|>'):
            self.assertEqual(parse_plain_action(reply, ['left','down'], final_action_line=True), 'left')
        for reply in ('<|FINAL|>left', 'left<|END|>', '<|FINAL|>up<|END|>\n<|FINAL|>left<|END|>',
                      '<|FINAL|>left<|END|> trailing text', '<|FINAL|>left\ndown<|END|>',
                      'I would go left.', '<|FINAL|>jump<|END|>'):
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                parse_plain_action(reply, ['left','down'], final_action_line=True)
        for reply, expected in [('Done.\n<|FINAL|>CLICK(329, 206)<|END|>', 'CLICK(329, 206)'),
                                ('<|FINAL|>WAIT<|END|>', 'WAIT')]:
            value = action_value(reply, final_action_line=True)
            self.assertEqual(value, expected)
            self.assertIsNotNone(osworld_replay.PLAIN_ACTION.fullmatch(value))

    def assert_task_prompt(self, messages):
        for marker in ('Explanation:', '<|FINAL|>', '<|END|>', 'Response format:', '200 words'):
            self.assertNotIn(marker, json.dumps(messages))

    def test_balrog_and_crafter_share_plain_action_driver(self):
        for benchmark in ('babyai-goto', 'crafter'):
            with self.subTest(benchmark=benchmark), TemporaryDirectory() as temp:
                game = FakeGame()
                replies = iter(['not an action', 'go forward', 'go forward'])
                def infer(request):
                    return {'response': dict(output_text=next(replies), stop_reason='eos', output_token_ids=[1])}
                result = stage2_balrog.run_episode(
                    sample=dict(task_id='dev', game=benchmark, seed=1), infer=infer, output_dir=Path(temp)/'episode',
                    run_tag='dev', run_type='smoke', method='ar', max_turns=3, max_new_tokens=8,
                    opener=game.open, repeat_final_lines=True, task_prompt_only=True)
                for q in result['requests']:
                    self.assert_task_prompt(q['messages'])
                    self.assertEqual(q['messages'][0]['content'], 'Move to the target.')
                feedback = result['requests'][1]['messages'][-1]['content'][0]['text']
                self.assertIn('No action was executed', feedback)
                self.assertIn('Allowed actions: go forward', feedback)
                self.assertEqual(game.actions, ['go forward', 'go forward'])
                self.assertTrue(result['summary']['success'])

    def test_sokoban_development_replay_matches_live_task_prompt(self):
        s = sokoban_agent
        legacy = dict(messages=[dict(role='system', content=s.INSTRUCTION), s.observation_message('a.png'),
                                dict(role='assistant', content='Explanation: push\n<|FINAL|>right<|END|>'),
                                s.observation_message('b.png', 'The box was pushed.', 1)])
        expected = [dict(role='system', content=s.TASK_INSTRUCTION), s.observation_message('a.png', task_prompt_only=True),
                    dict(role='assistant', content='right'),
                    s.observation_message('b.png', 'The box was pushed.', 1, task_prompt_only=True)]
        self.assertEqual(s.task_only_fixture(legacy)['messages'], expected)
        marked = s.task_only_fixture(legacy, final_action_line=True)['messages']
        self.assertEqual(marked[2]['content'], '<|FINAL|>right<|END|>')
        self.assertEqual(marked[3], s.observation_message('b.png', 'The box was pushed.', 1,
                                                          task_prompt_only=True, final_action_line=True))
        for message in (marked[1], marked[3]):
            self.assertIn(ACTION_LINE_INSTRUCTION, message['content'][-1]['text'])
            self.assertNotIn('Explanation:', str(message))
        self.assert_task_prompt(expected)
        self.assertIn('Explanation:', legacy['messages'][0]['content'])
        self.assertEqual(s.parse_action(' Right\n', task_prompt_only=True), 'right')
        for reply in ('', 'maybe left or right', 'up\ndown'):
            with self.assertRaises(ValueError):
                s.parse_action(reply, task_prompt_only=True)
        self.assertEqual(parse_plain_action('A', ['a', 'A']), 'A')

    def test_osworld_preserves_instruction_and_screenshot_and_logs_bare_action(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            shot = root/'shot.png'
            shot.write_bytes(b'frozen test screenshot')
            out = root/'episode'
            sample = dict(task_id='osworld-dev', instruction='Open the settings.', steps=[str(shot)] * 3)
            replies = iter(['CLICK(100, 220)', 'CLICK(100, 220)\nWAIT', 'DONE'])
            def infer(request):
                return {'response': dict(output_text=next(replies), stop_reason='eos', output_token_ids=[1])}
            result = osworld_replay.run_episode(sample, infer, out, task_prompt_only=True)
            self.assertEqual([e['action'] for e in result['events']], ['CLICK(100, 220)', None, 'DONE'])
            for q in result['requests']:
                self.assert_task_prompt(q['messages'])
                self.assertEqual(q['messages'][0]['content'], osworld_replay.TASK_SYSTEM)
                text, image = q['messages'][-1]['content']
                self.assertIn(sample['instruction'], text['text'])
                self.assertEqual(image['path'], str(shot))
            self.assertIn('200 words', osworld_replay.observation_message('task', shot, 0)['content'][-1]['text'])

    def test_four_measurements_use_identical_frozen_messages_and_reject_old_protocol(self):
        messages = [dict(role='system', content=sokoban_agent.TASK_INSTRUCTION),
                    sokoban_agent.observation_message('dev.png', task_prompt_only=True, final_action_line=True)]
        request = dict(task_id='dev', turn_id=0, messages=messages, generation=dict(max_new_tokens=8))
        frozen = dict(task_prompt_only=True, final_action_line=True, conditions=dict(full_history=request))
        methods = ['ar', 'eagle3', 'dflash', 'mmflash']
        observed = []
        def generate(method, q, bench):
            observed.append((method, q['messages']))
            return dict(tokens=[1], stop_reason='eos', accepted=0, verification_cycles=0,
                        timings=dict(prefill_seconds=1., decode_seconds=1.))
        backends = SimpleNamespace(Baselines=lambda *_:SimpleNamespace(generate=generate),
                                   torch=SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda _:0)))
        matrix = dict(task_prompt_only=True, final_action_line=True, enable_thinking=True, max_new_tokens=8, methods=methods)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {'scripts.method.qwen35_baselines':backends}):
            root = Path(tmp)
            path = root/'task.jsonl'
            q = dict(task_id='dev', turn=0, weight=1., benchmark='sokoban', task_file=str(path))
            for name in ('current','unmarked','legacy'):
                dest = root/name
                (dest/'results').mkdir(parents=True)
                if name == 'unmarked':
                    del frozen['final_action_line']
                elif name == 'legacy':
                    del frozen['task_prompt_only']
                path.write_text(json.dumps(frozen)+'\n')
                if name == 'current':
                    qwen35_main.measure(dest, dict(run_type='smoke',matrix=matrix), [q])
                    self.assertEqual(observed, [(method, messages) for method in methods] * 2)
                else:
                    with self.assertRaisesRegex(ValueError, 'Frozen prompt protocol'):
                        qwen35_main.measure(dest, dict(run_type='smoke',matrix=matrix), [q])
