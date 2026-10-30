"""Exact-loop stop rule: detector semantics, contracts, and identical AR/SD truncation."""
from copy import deepcopy
from pathlib import Path
import contextlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sdbench.contracts import request_fingerprint, validate_request, validate_response
from sdbench.repetition import RepetitionStop, normalize_rule, repetition_stop_index
from sdbench.runtime import stop_prefix

RULE = dict(max_period=8, min_repeats=3, min_tokens=4)


def brute_force_index(tokens, rule):
    """Reference: first n whose tail holds >= min_repeats copies of some p-period segment."""
    for n in range(len(tokens)):
        for p in range(1, rule['max_period'] + 1):
            run = 0
            j = n
            while j - p >= 0 and tokens[j] == tokens[j - p]:
                run += 1
                j -= 1
            if run >= max((rule['min_repeats'] - 1) * p, rule['min_tokens']):
                return n
    return None


class Detector(unittest.TestCase):
    def test_fires_after_required_copies(self):
        # Period 3, three copies need run >= 6, reached at index 8.
        tokens = [1, 2, 3] * 5
        self.assertEqual(repetition_stop_index(tokens, RULE), 8)
        self.assertEqual(brute_force_index(tokens, RULE), 8)

    def test_min_tokens_guards_short_periods(self):
        rule = dict(max_period=8, min_repeats=2, min_tokens=5)
        # Period 1 with two copies would fire at index 1 without min_tokens.
        self.assertEqual(repetition_stop_index([7] * 10, rule), 5)

    def test_matches_brute_force_on_mixed_sequences(self):
        import random
        rng = random.Random(7)
        for _ in range(300):
            tokens = [rng.randrange(4) for _ in range(rng.randrange(1, 40))]
            if rng.random() < .5:
                segment = [rng.randrange(6) for _ in range(rng.randrange(1, 6))]
                tokens += segment * rng.randrange(1, 6)
            with self.subTest(tokens=tokens):
                self.assertEqual(repetition_stop_index(tokens, RULE), brute_force_index(tokens, RULE))

    def test_period_longer_than_max_is_ignored(self):
        self.assertIsNone(repetition_stop_index(list(range(9)) * 4, RULE))

    def test_peek_does_not_commit(self):
        detector = RepetitionStop(RULE)
        for token in [1, 2, 3, 1, 2, 3, 1, 2]:
            self.assertFalse(detector.push(token))
        before = (list(detector.tokens), list(detector.runs))
        self.assertTrue(detector.peek(3))
        self.assertEqual((detector.tokens, detector.runs), before)
        self.assertTrue(detector.push(3))

    def test_rule_validation(self):
        self.assertEqual(normalize_rule(dict(RULE)), RULE)
        for bad in ({}, dict(RULE, extra=1), dict(RULE, min_repeats=1), dict(RULE, max_period=0),
                    dict(RULE, min_tokens=True), dict(RULE, max_period=2.0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_rule(bad)


class StopPriority(unittest.TestCase):
    def test_eos_before_repetition_before_length(self):
        loop = [1, 2, 3] * 3
        self.assertEqual(stop_prefix(loop, 20, [], RepetitionStop(RULE)), (loop, 'repetition'))
        self.assertEqual(stop_prefix(loop[:8] + [3], 20, [3], RepetitionStop(RULE)), (loop[:3], 'eos'))
        self.assertEqual(stop_prefix(loop, 9, [], RepetitionStop(RULE)), (loop, 'repetition'))
        self.assertEqual(stop_prefix(loop, 5, [], RepetitionStop(RULE)), (loop[:5], 'length'))
        self.assertEqual(stop_prefix(loop, 20, [], None), (loop, None))


def request(rule=RULE, max_new_tokens=40):
    generation = dict(max_new_tokens=max_new_tokens, temperature=0.0, eos_token_ids=[31])
    if rule is not None:
        generation['repetition_stop'] = rule
    return dict(request_id='r', benchmark='fixture', task_id='t', turn_id=0,
                messages=[dict(role='user', content='fixture')], generation=generation)


def response(tokens, stop, req):
    return dict(request_id='r', backend='fixture', model='m', method='ar', output_token_ids=tokens,
                output_text='', status='ok', stop_reason=stop, timings={}, metrics={},
                request_fingerprint=request_fingerprint(req))


class Contracts(unittest.TestCase):
    def test_request_normalization_keeps_old_fingerprints(self):
        base = request(None)
        self.assertNotIn('repetition_stop', validate_request(base)['generation'])
        null = deepcopy(base)
        null['generation']['repetition_stop'] = None
        self.assertEqual(request_fingerprint(null), request_fingerprint(base))
        self.assertEqual(validate_request(request())['generation']['repetition_stop'], RULE)
        self.assertNotEqual(request_fingerprint(request()), request_fingerprint(base))
        with self.assertRaises(ValueError):
            validate_request(request(dict(RULE, min_repeats=1)))

    def test_response_stop_must_be_first_trigger(self):
        req = request()
        loop = [1, 2, 3] * 3
        validate_response(response(loop, 'repetition', req), req)
        for tokens, stop, rule in ((loop + [1], 'repetition', RULE),    # ran past the trigger
                                   (loop[:-1], 'repetition', RULE),     # stopped before it fired
                                   (loop, 'repetition', None),          # rule not requested
                                   (loop + [31], 'eos', RULE)):         # eos after a missed trigger
            r = request(rule)
            with self.subTest(tokens=tokens, stop=stop), self.assertRaises(ValueError):
                validate_response(response(tokens, stop, r), r)
        capped = request(max_new_tokens=9)
        with self.assertRaises(ValueError):
            validate_response(response(loop, 'length', capped), capped)
        validate_response(response([1, 2, 3, 31], 'eos', req), req)


class DecodeAgreement(unittest.TestCase):
    """AR and SD must truncate a looping greedy output at the same token."""

    def setUp(self):
        import torch
        self.torch = torch
        # Greedy chain 5 -> 6 -> 10 -> 11 -> 12 -> 13 -> 10 ...: a period-4 loop after a lead-in.
        successor = {5: 6, 6: 10, 10: 11, 11: 12, 12: 13, 13: 10}
        table = torch.full((32, 32), -5.)
        for i in range(32):
            table[i, successor.get(i, 31)] = 5.
        self.table = table
        self.prompt = torch.tensor([[2, 5]])
        reference, last = [], 5
        for _ in range(60):
            last = successor.get(last, 31)
            reference.append(last)
        self.reference = reference

    def decode(self, proposer, rule, budget=60):
        from sdbench.backends.gemma_decode import decode_greedy
        torch, table = self.torch, self.table

        class Cache:
            def crop(self, length):
                pass

        class Target:
            def __call__(self, input_ids, **kwargs):
                return SimpleNamespace(logits=table[input_ids], hidden_states=(input_ids[..., None],))

        generation = dict(max_new_tokens=budget, eos_token_ids=[31], suppress_tokens=[],
                          repetition_penalty=1.0, temperature=0.)
        if rule is not None:
            generation['repetition_stop'] = rule
        return decode_greedy(Target(), {'input_ids': self.prompt}, generation,
                             proposer=proposer, cache_factory=Cache)

    def proposer(self, wrong):
        reference, prompt_length, torch = self.reference, self.prompt.shape[1], self.torch

        class Proposer:
            max_proposal_tokens = 3

            def _init_context(self, **kwargs):
                return None

            def _propose(self, output_ids, start, **kwargs):
                index = start - prompt_length
                draft = reference[index:index + 4]
                draft = draft + [0] * (4 - len(draft))
                draft[0] = int(output_ids[0, start])
                if wrong is not None:
                    draft[wrong + 1] = (draft[wrong + 1] + 1) % 30
                return SimpleNamespace(verify_input_ids=torch.tensor([draft]), draft_token_count=3)

            def _update(self, *args):
                pass

        return Proposer()

    def test_ar_and_sd_stop_at_rule_index(self):
        stop = repetition_stop_index(self.reference, RULE)
        expected = self.reference[:stop + 1]
        for wrong in ('ar', None, 0, 1, 2):
            with self.subTest(wrong=wrong):
                result = self.decode(None if wrong == 'ar' else self.proposer(wrong), RULE)
                self.assertEqual(result['tokens'], expected)
                self.assertEqual(result['stop_reason'], 'repetition')
                req = request(RULE, 60)
                validate_response(response(result['tokens'], 'repetition', req), req, cycles=result['cycles'])

    def test_trigger_inside_accepted_block_is_truncated(self):
        result = self.decode(self.proposer(None), RULE)
        last = result['cycles'][-1]
        self.assertLess(len(last['committed_token_ids']), 1 + len(last['accepted_token_ids']) + 1)

    def test_rule_absent_keeps_previous_behaviour(self):
        for wrong in ('ar', None):
            result = self.decode(None if wrong == 'ar' else self.proposer(wrong), None, budget=20)
            self.assertEqual((result['tokens'], result['stop_reason']), (self.reference[:20], 'length'))


class UnsupportedBackends(unittest.TestCase):
    def test_native_ar_rejects_rule(self):
        import torch
        from sdbench.backends.gemma import GemmaBackend
        backend = GemmaBackend.__new__(GemmaBackend)
        backend.torch, backend.target = torch, Mock()
        backend._new_cache, backend._attention_context = (lambda: None), contextlib.nullcontext
        with self.assertRaisesRegex(ValueError, 'repetition_stop'):
            backend._native_ar({'input_ids': torch.tensor([[1]])},
                               dict(max_new_tokens=4, eos_token_ids=[], suppress_tokens=[], repetition_stop=RULE))
        backend.target.generate.assert_not_called()

    def test_qwen_rejects_rule(self):
        from sdbench.backends.qwen import QwenBackend
        backend = QwenBackend.__new__(QwenBackend)
        with self.assertRaisesRegex(ValueError, 'repetition_stop'):
            backend._generate({'generation': {'repetition_stop': RULE}}, 0.)


if __name__ == '__main__':
    unittest.main()
