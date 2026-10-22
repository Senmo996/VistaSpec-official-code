"""Finite CPU integration; no model loading or GPU inference."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from sdbench.balrog_formal import (GAMES, aggregate, fatal_error, observation_signature,
                                  run_episode, schedule)
from sdbench.balrog_games import open_game
from sdbench.client import WorkerProtocolError, WorkerResponseError


class DummyEnvironment:
    def __init__(self):
        self.steps = 0
        self.closed = False

    def observation(self):
        return {'text': {'short_term_context': f'step {self.steps}'},
                'image': Image.new('RGB', (4, 4), (self.steps % 255, 0, 0))}

    def step(self, action):
        self.steps += 1
        return self.observation(), 0.0, False, False, {}

    def close(self):
        self.closed = True


class FormalGamesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ['BALROG_TEST_TMP'])
        self.out = Path(self.tmp.name)
        self.env = DummyEnvironment()
        self.sample = {'task_id': 'development-4242', 'game': 'babyai-goto', 'seed': 4242,
                       'initial_signature': observation_signature(self.env.observation())}
        self.config = {'max_turns': 64, 'profiles_path': 'unused',
                      'generation': {'max_new_tokens': 2048, 'temperature': 0.0, 'repetition_penalty': 1.0}}

    def tearDown(self):
        self.tmp.cleanup()

    def opener(self, *args, **kwargs):
        self.assertEqual(kwargs['max_steps'], 64)
        return self.env, self.env.observation(), {'max_steps': 64, 'actions': ['right'], 'instructions': 'move'}

    def response(self, stop='eos', content='<|ACTION|>right<|END|>'):
        return {'response': {'status': 'ok', 'output_text': '<|channel>thought\nreason<channel|>' + content,
            'output_token_ids': [5, 6, 7], 'stop_reason': stop, 'timings': {'model_seconds': 0.5},
            'metrics': {}, 'metadata': {'input_token_count': 25}}, 'cycles': []}

    def play(self, infer):
        return run_episode(sample=self.sample, config=self.config, infer=infer,
            output_dir=self.out / 'episode', run_tag='cpu-smoke', method='ar',
            worker_output=self.out / 'worker.jsonl', opener=self.opener, run_type='smoke')

    def test_interleaved_schedule_covers_exact_300_items(self):
        samples = [{'task_id': str(i), 'game': GAMES[i % 5]} for i in range(100)]
        blocks = schedule(samples)
        self.assertEqual(len(blocks), 5)
        self.assertEqual(blocks[1]['methods'], ['eagle3', 'dflash', 'ar'])
        self.assertEqual(sum(len(b['samples']) * len(b['methods']) for b in blocks), 300)
        for block in blocks:
            self.assertEqual([s['game'] for s in block['samples']], list(GAMES) * 4)

    def test_grouped_game_order_rejected(self):
        samples = [{'task_id': str(i), 'game': GAMES[i // 20]} for i in range(100)]
        with self.assertRaises(ValueError):
            schedule(samples)

    def test_64_turn_boundary_repeated_actions_and_default_penalty(self):
        requests = []
        def infer(request):
            requests.append(copy.deepcopy(request))
            return self.response()
        result = self.play(infer)
        self.assertEqual(result['termination'], 'turn_limit')
        self.assertEqual(result['environment_steps'], 64)
        self.assertEqual(result['metrics']['completion_tokens'], 192)
        self.assertTrue(self.env.closed)
        self.assertEqual(len(requests), 64)
        self.assertTrue(all(r['generation']['repetition_penalty'] == 1.0 for r in requests))
        self.assertEqual(len(requests[-1]['messages']), 128)

    def test_length_preserves_tokens_and_raw_text_without_executing_action(self):
        result = self.play(lambda request: self.response('length'))
        self.assertEqual(result['termination'], 'output_token_limit')
        self.assertEqual(result['metrics']['completion_tokens'], 3)
        self.assertEqual(self.env.steps, 0)
        self.assertIn('reason', (self.out / 'episode/assistant-000.txt').read_text())

    def test_invalid_action_can_recover(self):
        count = 0
        def infer(request):
            nonlocal count
            count += 1
            if count == 1:
                return self.response(content='wrong format')
            if count == 2:
                self.assertIn('no single valid action', request['messages'][-1]['content'][0]['text'])
                return self.response()
            return self.response('length')
        result = self.play(infer)
        self.assertEqual(result['invalid_actions'], 1)
        self.assertEqual(result['environment_steps'], 1)
        self.assertEqual(result['metrics']['completion_tokens'], 9)

    def test_context_error_preserved_as_task_end(self):
        record = self.response('error', 'partial')
        record['response']['status'] = 'error'
        record['response']['error'] = {'stage': 'generate', 'message': 'request exceeds configured context budget'}
        def infer(request):
            raise WorkerResponseError('context', record=record)
        result = self.play(infer)
        self.assertEqual(result['termination'], 'context_token_limit')
        self.assertEqual(result['metrics']['completion_tokens'], 3)

    def test_transport_failure_stops_and_retains_partial_evidence(self):
        def infer(request):
            raise WorkerProtocolError('corrupt protocol', record=self.response())
        with self.assertRaises(WorkerProtocolError):
            self.play(infer)
        summary = json.loads((self.out / 'episode/episode-summary.json').read_text())
        self.assertEqual(summary['termination'], 'infrastructure_error')
        self.assertEqual(summary['metrics']['completion_tokens'], 3)
        self.assertTrue(self.env.closed)

    def test_acceptance_uses_counts_and_timing_coverage(self):
        counts = dict(cycle_count=2, verification_cycle_count=2, proposal_count=10,
                      proposed_path_token_count=10, accepted_verified=4, accepted_committed=4,
                      committed_token_count=6)
        row = {'measurement_valid': True, 'completion_tokens': 6, 'request_wall_seconds': 1,
               'timings': {'model_seconds': 0.5}, 'decode_metrics': counts}
        missing = {'measurement_valid': True, 'completion_tokens': 1000, 'timings': {}}
        result = aggregate([row, row, missing])
        self.assertEqual(result['acceptance_rate'], 0.4)
        self.assertEqual(result['mean_accepted_length'], 2)
        self.assertEqual(result['model_tokens_per_second'], 12)
        self.assertIsNone(aggregate([])['acceptance_rate'])

    def test_nan_is_fatal_context_is_not(self):
        record = self.response()
        record['response']['error'] = {'stage': 'generate', 'message': 'NaN logits'}
        self.assertTrue(fatal_error(WorkerResponseError('nan', record=record)))
        record['response']['error']['message'] = 'context budget'
        self.assertFalse(fatal_error(WorkerResponseError('context', record=record)))

    def test_actual_five_games_limit_seed_repeatability_and_one_action(self):
        for game in GAMES:
            with self.subTest(game=game):
                signatures = []
                for repeat in range(2):
                    env, obs, meta = open_game(game, seed=4242, max_steps=64)
                    try:
                        self.assertEqual(meta['max_steps'], 64)
                        signatures.append(observation_signature(obs))
                        obs, reward, done, truncated, info = env.step(meta['actions'][0])
                        self.assertIn('image', obs)
                        self.assertTrue(meta['instructions'])
                    finally:
                        env.close()
                self.assertEqual(*signatures)


if __name__ == '__main__':
    unittest.main()
