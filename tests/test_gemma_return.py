"""ReTurn C1 + C2 for the Gemma EAGLE-3 / DFlash drafters (sdbench/backends/gemma_return.py), on CPU with tiny drafters.

Equivalence checked: the ReTurn drafter on the full request proposes exactly what the upstream drafter proposes on the
short request that contains only the kept rows (dropped rows never in the sequence), over several cycles.
EAGLE-3 pairs feature i with token i + 1 of the full sequence; the test makes the first dropped token of each gap equal
to the next kept token so the short request has the same pairs.
"""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/DeepSpec'))

from sdbench.backends.gemma_return import gemma_turn_keep, make_return_dflash, make_return_eagle3

TARGET_LAYERS = 6


def tiny(cls, path):
    c = json.loads((ROOT / path / 'config.json').read_text())
    c.update(hidden_size=64, intermediate_size=128, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
             global_head_dim=32, vocab_size=97, vocab_size_per_layer_input=97, num_target_layers=TARGET_LAYERS,
             target_layer_ids=[0, 2, 4], num_global_key_value_heads=1)
    if c.get('num_hidden_layers', 1) > 1:
        c.update(num_hidden_layers=2, layer_types=['full_attention'] * 2)
    for k in ('architectures', 'transformers_version', 'model_type', 'dtype'):
        c.pop(k, None)
    torch.manual_seed(0)
    return cls.draft_model_cls(cls.draft_model_cls.config_class(**c)).eval()


def proposer(cls, model):
    p = cls.__new__(cls)
    p.args = SimpleNamespace(temperature=0.0, confidence_threshold=0.0)
    p.target_model, p.draft_model = None, model
    return p


def features(rows, generator):
    return tuple(torch.randn(1, rows, 64, generator=generator) for _ in range(TARGET_LAYERS + 1))


class TurnKeepTest(unittest.TestCase):
    def test_recent_turns(self):
        sys_ = [105, 9731, 107, 50, 106]
        user = lambda x: [105, 2364, 107, x, 106]
        model = lambda x: [105, 4368, 107, x, 106]
        ids = [2] + sys_ + user(11) + model(21) + user(12) + model(22) + user(13) + model(23) + user(14) + [105, 4368, 107]
        keep = gemma_turn_keep(ids, observations=2, replies=2)
        kept = [t for t, k in zip(ids, keep) if k]
        self.assertEqual(kept, [2] + sys_ + user(12) + model(22) + user(13) + model(23) + user(14) + [105, 4368, 107])
        self.assertTrue(all(gemma_turn_keep(ids, None, None)))


class ReturnDraftTest(unittest.TestCase):
    def run_both(self, base_cls, path, make):
        model = tiny(base_cls, path)
        ret, up = proposer(make(base_cls), model), proposer(base_cls, model)
        block = ret.max_proposal_tokens
        g = torch.Generator().manual_seed(1)
        L = 14
        for keep in ([True] * L, [True] * 3 + [False] * 3 + [True] * 2 + [False] * 2 + [True] * 4):
            rows = [i for i, k in enumerate(keep) if k]
            tokens = torch.randint(5, 97, (1, L + 40), generator=g)
            for i in range(1, L):  # first dropped row of a gap carries the next kept token (same EAGLE pairs)
                if not keep[i] and keep[i - 1]:
                    tokens[0, i] = tokens[0, next(j for j in range(i, L) if keep[j])]
            hidden = features(L, g)
            full_ids, short_ids = tokens.clone(), torch.cat((tokens[:, rows], tokens[:, L:]), dim=1)
            n = len(rows)
            pos_full = torch.arange(full_ids.shape[1])[None]
            pos_short = torch.arange(short_ids.shape[1])[None]
            ret.set_keep(keep, torch, 'cpu')
            ctx_r = ret._init_context(initial_output=SimpleNamespace(hidden_states=hidden), output_ids=full_ids,
                                      position_ids=pos_full, num_input_tokens=L)
            ctx_u = up._init_context(initial_output=SimpleNamespace(hidden_states=tuple(h[:, rows] for h in hidden)),
                                     output_ids=short_ids, position_ids=pos_short, num_input_tokens=n)
            start_r, start_u = L, n
            for cycle in range(3):
                with torch.no_grad():
                    p_r = ret._propose(context=ctx_r, output_ids=full_ids, position_ids=pos_full, start=start_r)
                    p_u = up._propose(context=ctx_u, output_ids=short_ids, position_ids=pos_short, start=start_u)
                self.assertTrue(torch.equal(p_r.verify_input_ids, p_u.verify_input_ids), (keep, cycle))
                self.assertTrue(torch.allclose(p_r.draft_probs, p_u.draft_probs, atol=1e-6, rtol=0), (keep, cycle))
                cand = p_r.verify_input_ids
                accepted = min(2, cand.shape[1] - 1)
                nxt = torch.randint(5, 97, (1, 1), generator=g)
                verified = features(cand.shape[1], g)
                for ids, s in ((full_ids, start_r), (short_ids, start_u)):
                    ids[:, s:s + accepted + 1] = cand[:, :accepted + 1]
                    ids[:, s + accepted + 1:s + accepted + 2] = nxt
                v = SimpleNamespace(target_output=SimpleNamespace(hidden_states=verified), accepted_draft_tokens=accepted,
                                    next_token=nxt.squeeze(1), committed_tokens=torch.cat((cand[:, 1:accepted + 1], nxt), 1))
                with torch.no_grad():
                    ret._update(ctx_r, v)
                    up._update(ctx_u, v)
                start_r += accepted + 1
                start_u += accepted + 1
            self.assertLessEqual(block, 7)

    def test_eagle3(self):
        from deepspec.eval.eagle3.evaluator import Gemma4Eagle3Evaluator
        self.run_both(Gemma4Eagle3Evaluator, 'models/eagle3_gemma4_12b_ttt7', make_return_eagle3)

    def test_dflash(self):
        from deepspec.eval.dspark.evaluator import Gemma4DSparkEvaluator
        self.run_both(Gemma4DSparkEvaluator, 'models/dflash_gemma4_12b_block7', make_return_dflash)


if __name__ == '__main__':
    unittest.main()
