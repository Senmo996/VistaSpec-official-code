"""Greedy repetition semantics, causal SD verification and frozen policy wiring."""
from copy import deepcopy
import contextlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from transformers import RepetitionPenaltyLogitsProcessor


class GreedyRepetitionTest(unittest.TestCase):
    def test_contract_accepts_penalty_but_never_nonzero_temperature(self):
        from sdbench.contracts import validate_request
        request = dict(request_id='r', benchmark='fixture', task_id='dev', turn_id=0,
                       messages=[dict(role='user', content='fixture')],
                       generation=dict(max_new_tokens=8, temperature=0, repetition_penalty=1.08))
        self.assertEqual(validate_request(request)['generation']['repetition_penalty'], 1.08)
        for field, bad in [('temperature', 0.01), ('temperature', True),
                           ('repetition_penalty', .9), ('repetition_penalty', True),
                           ('repetition_penalty', float('inf')), ('repetition_penalty', float('nan'))]:
            case = deepcopy(request)
            case['generation'][field] = bad
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                validate_request(case)

    def test_each_verification_position_uses_only_its_causal_prefix(self):
        from sdbench.backends.gemma_decode import _target_tokens
        history = torch.tensor([[0, 0]])
        candidates = torch.tensor([[1, 2, 3]])
        # Candidate 2 must not be penalized at the first verification position.
        logits = torch.tensor([[[3., -2., 2.9, 2.8, -3.],
                                [3., -2., 2.9, 2.8, -3.],
                                [-8., -2., -4., -9., -3.]]])
        original = logits.clone()
        processor = RepetitionPenaltyLogitsProcessor(2.0)
        expected = torch.stack([processor(torch.cat((history, candidates[:, :i+1]), 1),
                                          logits[:, i, :]).argmax(-1)
                                for i in range(3)], dim=1)
        self.assertEqual(expected.tolist(), [[2, 3, 4]])
        actual = _target_tokens(logits, [], history=history, candidates=candidates, repetition_penalty=2.)
        self.assertEqual(actual.tolist(), expected.tolist())
        self.assertTrue(torch.equal(logits, original))

    def test_prompt_penalty_applies_once_per_token_and_respects_suppression(self):
        from sdbench.backends.gemma_decode import _target_tokens
        ids = torch.tensor([[0, 0, 0, 1]])
        logits = torch.tensor([[[4., -2., 1.1, -3.]]])
        # Repeated occurrence of 0 does not mean applying 2**3 penalty.
        self.assertEqual(_target_tokens(logits, [], history=ids, repetition_penalty=2.).item(), 0)
        self.assertEqual(_target_tokens(logits, [0], history=ids, repetition_penalty=2.).item(), 2)

    def test_sd_matches_hf_reference_after_acceptance_rejection_eos_and_caps(self):
        from sdbench.backends.gemma_decode import decode_greedy
        generator = torch.Generator().manual_seed(123)
        table = torch.randn(32, 32, generator=generator) + 4
        prompt = torch.tensor([[2, 3, 3]])
        processor = RepetitionPenaltyLogitsProcessor(2.)
        sequence = prompt.clone()
        for _ in range(20):
            next_id = processor(sequence, table[sequence[:, -1]]).argmax(-1, keepdim=True)
            sequence = torch.cat((sequence, next_id), 1)
        reference = sequence[0, prompt.shape[1]:].tolist()

        class Cache:
            def crop(self, length):
                pass

        class Target:
            def __call__(self, input_ids, **kwargs):
                return SimpleNamespace(logits=table[input_ids], hidden_states=(input_ids[..., None],))

        class Proposer:
            max_proposal_tokens = 3

            def __init__(self, wrong):
                self.wrong = wrong

            def _init_context(self, **kwargs):
                return None

            def _propose(self, output_ids, start, **kwargs):
                index = start - prompt.shape[1]
                draft = reference[index:index+4]
                draft = draft + [31] * (4 - len(draft))
                draft[0] = int(output_ids[0, start])
                if self.wrong is not None:
                    draft[self.wrong+1] = (draft[self.wrong+1] + 1) % 32
                return SimpleNamespace(verify_input_ids=torch.tensor([draft]), draft_token_count=3)

            def _update(self, *args):
                pass

        for wrong in ('ar', None, 0, 1, 2):
            for cap, eos in ((12, []), (2, []), (12, [reference[2]])):
                with self.subTest(wrong=wrong, cap=cap, eos=eos):
                    expected = reference[:cap]
                    if eos:
                        expected = expected[:expected.index(eos[0])+1]
                    actual = decode_greedy(Target(), {'input_ids': prompt},
                        dict(max_new_tokens=cap, eos_token_ids=eos, suppress_tokens=[],
                             repetition_penalty=2., temperature=0.),
                        proposer=None if wrong == 'ar' else Proposer(wrong), cache_factory=Cache)
                    self.assertEqual(actual['tokens'], expected)
                    self.assertEqual(actual['stop_reason'], 'eos' if eos else 'length')

    def test_native_ar_forwards_penalty_and_keeps_sampling_disabled(self):
        from sdbench.backends.gemma import GemmaBackend
        backend = GemmaBackend.__new__(GemmaBackend)
        backend.torch = torch
        backend.target = Mock()
        backend.target.generate.return_value = torch.tensor([[1, 2, 3]])
        backend._new_cache = lambda: None
        backend._attention_context = contextlib.nullcontext
        with patch('torch.cuda.synchronize'):
            backend._native_ar({'input_ids': torch.tensor([[1, 2]])},
                dict(max_new_tokens=1, temperature=0., repetition_penalty=1.08,
                     eos_token_ids=[], suppress_tokens=[]))
        settings = backend.target.generate.call_args.kwargs
        self.assertEqual(settings['repetition_penalty'], 1.08)
        self.assertIs(settings['do_sample'], False)
        self.assertIsNone(settings['temperature'])  # HF ignores sampling knobs in greedy mode.

    def test_qwen_rejects_unsupported_penalty_before_preprocessing(self):
        from sdbench.backends.qwen import QwenBackend
        backend = QwenBackend.__new__(QwenBackend)
        with self.assertRaisesRegex(ValueError, 'repetition_penalty'):
            backend._generate({'generation': {'repetition_penalty': 1.08}}, 0.)


class FrozenGenerationPolicyTest(unittest.TestCase):
    def setUp(self):
        from test_formal_run import FormalRunnerTest
        self.fixture = FormalRunnerTest(methodName='runTest')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def configure(self, policy):
        f = self.fixture
        document = json.loads(f.workers.read_text())
        document['generation_overrides'] = policy
        f.workers.write_text(json.dumps(document))
        return document

    def test_policy_frozen_and_passed_to_all_agents_and_warmups(self):
        from sdbench.formal_run import run_prepared
        f = self.fixture
        policy = dict(temperature=0., repetition_penalty=1.08)
        self.configure(policy)
        directory = f.prepare()
        run = json.loads((directory / 'run.json').read_text())
        self.assertEqual(run.get('generation_overrides'), policy)
        requests = json.loads((directory / 'inputs/requests.json').read_text())
        for request in requests.values():
            self.assertEqual(request['generation']['repetition_penalty'], 1.08)
            self.assertEqual(request['generation']['temperature'], 0.)
            self.assertEqual(request['generation']['max_new_tokens'], 2048)
        state, deps = f.dependencies()
        original = deps['agent_runner']
        seen = []
        def agent(client, initial, *args, **kwargs):
            seen.append(initial['generation'])
            return original(client, initial, *args, **kwargs)
        deps['agent_runner'] = agent
        self.assertEqual(run_prepared(root=f.root, run_dir=directory, **deps), 0)
        self.assertEqual(len(seen), 9)
        for generation in seen + [r['generation'] for _, r, _ in state['calls']]:
            self.assertEqual(generation['repetition_penalty'], 1.08)
            self.assertEqual(generation['temperature'], 0.)

    def test_invalid_override_is_rejected_before_creating_run(self):
        for index, policy in enumerate(({'temperature': .01}, {'max_new_tokens': 5},
                       {'do_sample': True}, {'repetition_penalty': True}, [])):
            self.configure(policy)
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                self.fixture.prepare(run_tag=f'20261022-010000-invalid-{index}')

    def test_formal_validation_binds_policy_as_well_as_workers(self):
        from sdbench.formal_run import _validate_workers, canonical_sha256
        f = self.fixture
        f.configure_formal_fixture()
        document = self.configure(dict(temperature=0., repetition_penalty=1.08))
        with self.assertRaisesRegex(ValueError, 'generation.*hash'):
            _validate_workers(document, f.root, 'formal')
        document['validation']['generation_overrides_sha256'] = canonical_sha256(document['generation_overrides'])
        self.assertTrue(_validate_workers(document, f.root, 'formal'))
        document['generation_overrides']['repetition_penalty'] = 1.10
        with self.assertRaisesRegex(ValueError, 'generation.*hash'):
            _validate_workers(document, f.root, 'formal')


if __name__ == '__main__':
    unittest.main()
