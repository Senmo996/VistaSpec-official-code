"""CPU checks for the BALROG image ablation: input construction, measurement guards and statistics."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.image_ablation.image_ablation import (CONDITIONS, METHODS, REPETITION_STOP, compare_measurements,
    conditions, measurement, metric_matrix, paired_bootstrap, strip_images, text_view, with_stop_rule)
from scripts.image_ablation import run_image_ablation
from scripts.image_ablation.run_image_ablation import condition_order
from sdbench.client import WorkerExitedError, WorkerResponseError
import json
import tempfile
from pathlib import Path as _Path
from unittest.mock import patch
from sdbench.contracts import request_fingerprint


def source_request(turns=2):
    messages = [{'role': 'system', 'content': 'You are an agent. Your goal is to go to the red ball.'}]
    for turn in range(turns):
        messages.append({'role': 'user', 'content': [
            {'type': 'text', 'text': f'Current observation:\na red ball {turn + 1} steps forward'},
            {'type': 'image', 'path': f'/frozen/observation-{turn:03d}.png', 'sha256': 'a' * 64}]})
        if turn + 1 < turns:
            messages.append({'role': 'assistant', 'content': '<|ACTION|>go forward<|END|>'})
    return {'request_id': 'run:ar:babyai-goto-01-s1:1', 'benchmark': 'balrog-babyai-goto',
            'task_id': 'babyai-goto-01-s1', 'turn_id': turns - 1, 'messages': messages,
            'generation': {'max_new_tokens': 8192, 'temperature': 0.0, 'repetition_penalty': 1.0}}


class InputConstruction(unittest.TestCase):
    def test_text_only_removes_every_image_and_keeps_all_text(self):
        pair, removed = conditions(source_request(3))
        self.assertEqual(removed, 3)
        blocks = [b for m in pair['text_only']['messages'] if isinstance(m['content'], list) for b in m['content']]
        self.assertTrue(blocks and all(b['type'] == 'text' for b in blocks))
        self.assertEqual(text_view(pair['text_only']), text_view(pair['with_image']))
        self.assertEqual(text_view(pair['with_image']), text_view(source_request(3)))
        self.assertTrue(pair['with_image']['request_id'].endswith('/with_image'))
        self.assertTrue(pair['text_only']['request_id'].endswith('/text_only'))
        self.assertNotEqual(request_fingerprint(pair['with_image']), request_fingerprint(pair['text_only']))

    def test_with_image_keeps_source_content(self):
        pair, _ = conditions(source_request())
        original = deepcopy(source_request())
        self.assertEqual(pair['with_image']['messages'], original['messages'])

    def test_source_is_not_modified(self):
        request = source_request()
        before = deepcopy(request)
        conditions(request)
        self.assertEqual(request, before)

    def test_request_without_images_is_rejected(self):
        request, _ = strip_images(source_request())
        with self.assertRaises(ValueError):
            conditions(request)

    def test_image_only_message_is_rejected_rather_than_emptied(self):
        request = source_request(1)
        request['messages'][1]['content'] = [request['messages'][1]['content'][1]]
        with self.assertRaises(ValueError):
            strip_images(request)

    def test_condition_order_alternates(self):
        task = {'rank': 0}
        self.assertEqual(condition_order(task, 0, 0), CONDITIONS)
        self.assertEqual(condition_order(task, 1, 0), tuple(reversed(CONDITIONS)))
        self.assertEqual(condition_order(task, 0, 1), tuple(reversed(CONDITIONS)))


def fake_record(request, method, tokens, *, images=1, decode=10.0, prefill=1.0, accepted=0, cycles=None):
    cycles = cycles or len(tokens)
    per =[tokens[i:i + max(1, len(tokens) // cycles)] for i in range(0, len(tokens), max(1, len(tokens) // cycles))]
    return {'response': {
        'status': 'ok', 'method': method, 'request_fingerprint': request_fingerprint(request),
        'output_token_ids': list(tokens), 'output_text': '<|channel>thought\n<channel|><|ACTION|>go forward<|END|>',
        'stop_reason': 'eos',
        'metadata': {'input_token_count': 600 + 256 * images, 'image_count': images,
                     'visual_token_count': 256 * images, 'comparison': {'dtype': 'float32'}},
        'timings': {'prefill_seconds': prefill, 'decode_seconds': decode, 'total_seconds': prefill + decode + .1},
        'metrics': {'cycle_count': len(per), 'verification_cycle_count': 0 if method == 'ar' else len(per),
                    'proposal_count': 0, 'proposed_path_token_count': 0 if method == 'ar' else 7 * len(per),
                    'accepted_committed': accepted, 'accepted_verified': accepted,
                    'committed_token_count': len(tokens)}},
        'cycles': [{'committed_token_ids': c} for c in per]}


TASK = {'task_id': 'babyai-goto-01-s1', 'rank': 0, 'game': 'babyai-goto',
        'allowed_actions': ['turn left', 'turn right', 'go forward']}


def item_for(request, source_tokens):
    pair, _ = conditions(request)
    return {'source_request_id': request['request_id'], 'turn': request['turn_id'], 'conditions': pair,
            'source_output': {'token_ids': source_tokens, 'stop_reason': 'eos'}}


class MeasurementGuards(unittest.TestCase):
    def setUp(self):
        self.item = item_for(source_request(), [1, 2, 3, 4])

    def test_with_image_reports_source_reproduction_and_valid_action(self):
        record = fake_record(self.item['conditions']['with_image'], 'ar', [1, 2, 3, 4])
        row = measurement(record, self.item, 'with_image', 'ar', TASK, 0, 'w')
        self.assertTrue(row['source_output_exact'])
        self.assertTrue(row['protocol_valid'])
        self.assertEqual(row['final_action'], 'go forward')
        self.assertEqual(row['model_seconds'], 11.0)

    def test_text_only_has_no_source_reproduction_claim(self):
        record = fake_record(self.item['conditions']['text_only'], 'ar', [9, 9], images=0)
        row = measurement(record, self.item, 'text_only', 'ar', TASK, 0, 'w')
        self.assertIsNone(row['source_output_exact'])

    def test_text_only_with_model_images_is_rejected(self):
        record = fake_record(self.item['conditions']['text_only'], 'ar', [9, 9], images=1)
        with self.assertRaises(ValueError):
            measurement(record, self.item, 'text_only', 'ar', TASK, 0, 'w')

    def test_answer_to_other_condition_is_rejected(self):
        record = fake_record(self.item['conditions']['with_image'], 'ar', [1, 2])
        with self.assertRaises(ValueError):
            measurement(record, self.item, 'text_only', 'ar', TASK, 0, 'w')

    def test_cycle_tokens_must_match_output(self):
        record = fake_record(self.item['conditions']['with_image'], 'ar', [1, 2, 3, 4])
        record['cycles'][0]['committed_token_ids'] = [7]
        with self.assertRaises(ValueError):
            measurement(record, self.item, 'with_image', 'ar', TASK, 0, 'w')

    def test_method_disagreement_is_detected(self):
        request = self.item['conditions']['with_image']
        a = measurement(fake_record(request, 'ar', [1, 2, 3]), self.item, 'with_image', 'ar', TASK, 0, 'a')
        b = measurement(fake_record(request, 'eagle3', [1, 2, 5]), self.item, 'with_image', 'eagle3', TASK, 0, 'b')
        check = compare_measurements(a, b)
        self.assertFalse(check['matched'])
        self.assertEqual(check['first_token_difference'], 2)
        c = measurement(fake_record(request, 'dflash', [1, 2, 3]), self.item, 'with_image', 'dflash', TASK, 0, 'c')
        self.assertTrue(compare_measurements(a, c)['matched'])


def synthetic_rows(text_sd_decode, image_sd_decode, tasks=8):
    rows = []
    for t in range(tasks):
        task = dict(TASK, task_id=f'task-{t}', rank=t, game='babyai-goto' if t % 2 else 'baba-goto')
        request = source_request()
        request['task_id'] = task['task_id']
        item = item_for(request, [1, 2, 3, 4])
        for condition in CONDITIONS:
            for method in METHODS:
                decode = 10.0 if method == 'ar' else (text_sd_decode if condition == 'text_only' else image_sd_decode)
                decode *= 1 + 0.01 * t
                record = fake_record(item['conditions'][condition], method, [1, 2, 3, 4],
                                     images=0 if condition == 'text_only' else 1, decode=decode,
                                     accepted=0 if method == 'ar' else 4)
                rows.append(measurement(record, item, condition, method, task, 0, 'w'))
    return rows, {f'task-{t}': ('babyai-goto' if t % 2 else 'baba-goto') for t in range(tasks)}


class StopRule(unittest.TestCase):
    def test_both_conditions_get_the_same_rule_and_text(self):
        item = item_for(source_request(), [1, 2, 3, 4])
        ruled = with_stop_rule(item, REPETITION_STOP)
        for condition in CONDITIONS:
            self.assertEqual(ruled['conditions'][condition]['generation']['repetition_stop'], REPETITION_STOP)
            self.assertEqual(text_view(ruled['conditions'][condition]), text_view(item['conditions'][condition]))
            self.assertNotIn('repetition_stop', item['conditions'][condition]['generation'])
        self.assertIs(with_stop_rule(item, None), item)

    def test_response_to_unruled_request_is_rejected(self):
        item = item_for(source_request(), [1, 2, 3, 4])
        ruled = with_stop_rule(item, REPETITION_STOP)
        good = fake_record(ruled['conditions']['with_image'], 'ar', [1, 2, 3, 4])
        self.assertTrue(measurement(good, ruled, 'with_image', 'ar', TASK, 0, 'w')['source_output_exact'])
        stale = fake_record(item['conditions']['with_image'], 'ar', [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            measurement(stale, ruled, 'with_image', 'ar', TASK, 0, 'w')


class Statistics(unittest.TestCase):
    def test_faster_text_only_decode_is_resolved_as_text_better(self):
        rows, games = synthetic_rows(text_sd_decode=4.0, image_sd_decode=5.0)
        matrix = metric_matrix(rows)
        self.assertAlmostEqual(matrix['text_vs_image']['eagle3']['decode_speedup_ratio'], 1.25)
        result = paired_bootstrap(rows, games, replicates=200)
        self.assertEqual(result['methods']['eagle3']['decode_speedup_ratio']['verdict'], 'text_only_better')
        self.assertEqual(result['strata'], {'baba-goto': 4, 'babyai-goto': 4})

    def test_identical_conditions_are_not_called_different(self):
        rows, games = synthetic_rows(text_sd_decode=5.0, image_sd_decode=5.0)
        result = paired_bootstrap(rows, games, replicates=200)
        for method in ('eagle3', 'dflash'):
            entry = result['methods'][method]['decode_speedup_ratio']
            self.assertAlmostEqual(entry['point'], 1.0)
            self.assertEqual(entry['verdict'], 'no_resolved_difference')

    def test_slower_text_only_decode_is_resolved_as_image_better(self):
        rows, games = synthetic_rows(text_sd_decode=6.0, image_sd_decode=5.0)
        result = paired_bootstrap(rows, games, replicates=200)
        self.assertEqual(result['methods']['dflash']['decode_speedup_ratio']['verdict'], 'with_image_better')

    def test_bootstrap_is_reproducible(self):
        rows, games = synthetic_rows(text_sd_decode=4.5, image_sd_decode=5.0)
        self.assertEqual(paired_bootstrap(rows, games, replicates=100), paired_bootstrap(rows, games, replicates=100))


class FakeWorker:
    """Stands in for StreamWorkerClient; SCRIPT maps (method, request_id) to per-call failure actions."""
    SCRIPT = {}
    started = []

    def __init__(self, *, config, **kwargs):
        self.method = _Path(config).stem
        FakeWorker.started.append(self.method)

    def __enter__(self):
        return self

    def close(self, graceful=True):
        return 0

    def send(self, request):
        if 'warmup' in request['request_id']:
            return {}
        actions = FakeWorker.SCRIPT.get((self.method, request['request_id']), [])
        action = actions.pop(0) if actions else None
        if action == 'exit':
            raise WorkerExitedError('fixture worker died')
        if action == 'response_error':
            raise WorkerResponseError('fixture backend error')
        tokens = [1, 2, 3, 5] if action == 'diverge' else [1, 2, 3, 4]
        images = 0 if request['request_id'].endswith('/text_only') else 1
        return fake_record(request, self.method, tokens, images=images, accepted=0 if self.method == 'ar' else 2)


class LaneFaultTolerance(unittest.TestCase):
    """A failing request, crash or disagreement is recorded and the lane carries on."""

    def build(self, turns=3, restarts=3):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        out = _Path(self.tmp.name) / 'run'
        (out / 'results').mkdir(parents=True)
        (out / 'retries.json').write_text(json.dumps({'attempts': []}))
        lines, self.ids = [], []
        for turn in range(turns):
            request = source_request()
            request['request_id'] = f'src:babyai-goto-01-s1:{turn}'
            request['turn_id'] = turn
            item = item_for(request, [1, 2, 3, 4])
            lines.append(json.dumps(item))
            self.ids.append(item['conditions'])
        task_file = out / 'task.jsonl'
        task_file.write_text('\n'.join(lines) + '\n')
        self.manifest = dict(tasks=[dict(TASK, turns=turns, task_file=str(task_file))], source_turns=turns,
                             measured_responses=turns * 6, task_count=1)
        (out / 'manifest.json').write_text(json.dumps(self.manifest))
        self.run = dict(run_tag='fixture', run_type='formal', manifest=str(out / 'manifest.json'),
            gpu_pairs=[['g0', 'g1']] * 4, method_orders=[list(METHODS)] * 4, warmups=[{'request_id': 'w'}],
            logs=dict(launcher=str(out / 'x.launcher.log')), repetition_stop=REPETITION_STOP,
            budget=dict(request_timeout=60, maximum_worker_restarts_per_lane=restarts),
            acceptance_thresholds=dict(max_excluded_turn_fraction=0.01),
            statistics=dict(replicates=50, seed=1, primary=[], decision_rule=''))
        (out / 'run.json').write_text(json.dumps(self.run))
        FakeWorker.SCRIPT, FakeWorker.started = {}, []
        return out

    def rid(self, turn, condition):
        return f'src:babyai-goto-01-s1:{turn}/{condition}'

    def run_lane(self, out):
        with patch.object(run_image_ablation, 'StreamWorkerClient', FakeWorker), \
             patch.object(run_image_ablation, 'install_signals', lambda: None), \
             patch.object(run_image_ablation.subprocess, 'check_output', return_value='0\n0\n'):
            run_image_ablation.lane(str(out), 0)
        exit_record = json.loads((out / 'results/group0-exit.json').read_text())
        failures = [json.loads(l) for l in (out / 'results/group0-failures.jsonl').open()]
        return exit_record, failures

    def test_errors_are_isolated_and_reported(self):
        out = self.build()
        FakeWorker.SCRIPT = {('eagle3', self.rid(0, 'text_only')): ['response_error'],
                             ('ar', self.rid(1, 'with_image')): ['exit'],
                             ('dflash', self.rid(2, 'with_image')): ['diverge']}
        exit_record, failures = self.run_lane(out)
        self.assertEqual(exit_record['exit_code'], 0)
        self.assertEqual((exit_record['completed_responses'], exit_record['failed_cells'],
                          exit_record['skipped_cells']), (17, 1, 0))
        self.assertEqual((exit_record['method_mismatches'], exit_record['worker_restarts']), (1, 1))
        self.assertEqual([(f['kind'], f['method'], f['turn']) for f in failures], [('request', 'eagle3', 0)])
        result = run_image_ablation.finalize(out, self.run, self.manifest, [0])
        self.assertEqual(result['coverage']['analysed_turns'], 1)
        self.assertEqual((result['coverage']['incomplete_turns'], result['coverage']['method_mismatch_turns']), (1, 1))
        self.assertEqual(result['state'], 'completed_with_gaps')
        self.assertFalse(result['check_passed'])
        self.assertIn('text_vs_image', result)

    def test_exhausted_restart_budget_skips_only_that_method(self):
        out = self.build(restarts=1)
        FakeWorker.SCRIPT = {('ar', self.rid(0, 'with_image')): ['exit', 'exit']}
        exit_record, failures = self.run_lane(out)
        self.assertEqual(exit_record['exit_code'], 0)
        kinds = Counter((f['method'], f['kind']) for f in failures)
        self.assertEqual(kinds, Counter({('ar', 'request'): 1, ('ar', 'skipped'): 5}))
        self.assertEqual(exit_record['completed_responses'], 12)
        self.assertEqual(FakeWorker.started.count('eagle3'), 1)
        self.assertEqual(FakeWorker.started.count('dflash'), 1)
        result = run_image_ablation.finalize(out, self.run, self.manifest, [0])
        self.assertEqual(result['coverage']['analysed_turns'], 0)
        self.assertNotIn('text_vs_image', result)

    def test_clean_run_passes_and_failed_lane_marks_partial(self):
        out = self.build()
        exit_record, failures = self.run_lane(out)
        self.assertEqual((exit_record['completed_responses'], failures), (18, []))
        result = run_image_ablation.finalize(out, self.run, self.manifest, [0])
        self.assertEqual((result['state'], result['check_passed']), ('completed', True))
        (out / 'results/comparison.json').unlink()
        (out / 'results/task-metrics.json').unlink()
        partial = run_image_ablation.finalize(out, self.run, self.manifest, [0, 1])
        self.assertEqual((partial['state'], partial['check_passed']), ('partial', False))


class RunnerSmokeCheck(unittest.TestCase):
    def smoke(self, hashes, passed=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = _Path(tmp.name) / '20261030-000000-image-ablation-development-abcdef'
        out.mkdir()
        (out / 'run.json').write_text(json.dumps(dict(run_type='smoke', source_hashes=hashes, gpu_pairs=self.pairs)))
        (out / 'summary.json').write_text(json.dumps(dict(exit_code=0 if passed else 1, check_passed=passed)))
        return out

    pairs = [['a', 'b'], ['c', 'd']]

    def test_formal_requires_a_passed_smoke_of_the_current_code_and_pairs(self):
        from scripts.common.alfworld_runs import digest
        current = {str(p.relative_to(ROOT)): digest(p) for p in run_image_ablation.source_paths()}
        run_image_ablation.check_runner_smoke(self.smoke(current), self.pairs)
        with self.assertRaisesRegex(ValueError, 'different GPU pairs'):
            run_image_ablation.check_runner_smoke(self.smoke(current), self.pairs[:1])
        stale = dict(current, **{next(iter(current)): '0' * 64})
        with self.assertRaisesRegex(ValueError, 'changed since the smoke'):
            run_image_ablation.check_runner_smoke(self.smoke(stale), self.pairs)
        with self.assertRaisesRegex(ValueError, 'did not pass'):
            run_image_ablation.check_runner_smoke(self.smoke(current, passed=False), self.pairs)

    def test_excluding_a_gpu_drops_its_whole_pair(self):
        source = json.loads((run_image_ablation.SOURCE_RUN / 'run.json').read_text())
        groups = [[d['uuid'] for d in g] for g in source['groups']]
        target = next(d for g in source['groups'] for d in g if d['index'] == 4)
        for key in ('4', target['uuid']):
            kept, dropped = run_image_ablation.select_pairs((key,))
            self.assertEqual(len(kept), len(groups) - 1)
            self.assertIn(target['uuid'], dropped[0])
            self.assertTrue(all(target['uuid'] not in pair for pair in kept))
        self.assertEqual(run_image_ablation.select_pairs()[0], groups)
        with self.assertRaisesRegex(ValueError, 'Unknown GPUs'):
            run_image_ablation.select_pairs(('99',))


if __name__ == '__main__':
    unittest.main()
