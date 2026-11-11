"""CPU checks for the extra Qwen2.5-VL drafters (sdbench/backends/agent_baselines.py).

Run: PYTHONPATH=. envs/qwen-msd/bin/python -m unittest tests.test_agent_baselines
"""
from pathlib import Path
import sys
import unittest

import torch

from sdbench.backends.agent_baselines import IMAGE_PAD, chunk_eagle3_prefill, pld_draft
from sdbench.backends.hivis import turn_draft_attention

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'third_party/MMSpec'))


class PldSimulationTest(unittest.TestCase):
    def test_cycles_follow_the_greedy_output(self):
        from scripts.method.simulate_pld import simulate
        output = [1, 2, 3, 4, 7, 8, 9, 0]
        # Three cycles without a match add 2, 3 and 4; then the last four tokens 1,2,3,4 match the prompt start,
        # the draft 7,8,9,... is accepted for three tokens and the target adds 0.
        self.assertEqual(simulate([1, 2, 3, 4, 7, 8, 9], output, 4, 10), (4, 1, 3))
        cycles, _, accepted = simulate([5, 1, 2, 3, 4, 6, 6, 6, 1, 2, 3], [4, 6, 6, 6, 9], 4, 10)
        self.assertEqual(cycles + accepted, 4)  # every cycle commits its accepted tokens plus one


class PldTest(unittest.TestCase):
    def test_latest_match_and_length(self):
        ids = [5, 6, 7, 8, 1, 2, 9, 5, 6, 7, 8, 3, 4, 0, 0, 5, 6, 7, 8]
        self.assertEqual(pld_draft(ids, 4, 3), [3, 4, 0])  # the later of the two earlier matches
        self.assertEqual(pld_draft(ids, 4, 10), [3, 4, 0, 0, 5, 6, 7, 8])  # clipped at the end of the ids

    def test_no_match_short_and_image_rules(self):
        self.assertEqual(pld_draft([1, 2, 3, 4, 5, 6], 4, 5), [])
        self.assertEqual(pld_draft([1, 2, 3], 4, 5), [])
        self.assertEqual(pld_draft([1, IMAGE_PAD, 3, 4, 9, 1, IMAGE_PAD, 3, 4], 4, 5), [])  # query holds an image token
        ids = [1, 2, 3, 4, 7, 8, 1, 2, 3, 4, IMAGE_PAD, 1, 2, 3, 4]
        self.assertEqual(pld_draft(ids, 4, 2), [7, 8])  # the latest continuation holds an image token, so skip it


class PadImageIdsTest(unittest.TestCase):
    def test_only_image_ids_become_pad(self):
        from sdbench.backends.agent_baselines import pad_drafter_image_ids
        seen = {}

        class Draft:
            def topK_genrate(self, hidden_states, input_ids, head, processor):
                seen['ids'] = input_ids.tolist()
                return 'tree'

        draft = Draft()
        pad_drafter_image_ids(draft, 151643)
        ids = torch.tensor([[5, IMAGE_PAD, IMAGE_PAD, 7]])
        self.assertEqual(draft.topK_genrate(None, ids, None, None), 'tree')
        self.assertEqual(seen['ids'], [[5, 151643, 151643, 7]])
        self.assertEqual(ids.tolist(), [[5, IMAGE_PAD, IMAGE_PAD, 7]])  # the caller's ids are untouched


def tiny_eagle3():
    from method.eagle3.cnets import Model
    from method.eagle3.configs import EConfig
    config = EConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, intermediate_size=48, rms_norm_eps=1e-6,
                     vocab_size=97, draft_vocab_size=40, max_position_embeddings=64, pad_token_id=0, hidden_act='silu',
                     num_hidden_layers=1, pretraining_tp=1, rope_scaling=None)
    torch.manual_seed(0)
    model = Model(config, total_tokens=8, depth=3, top_k=3).float().eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    return model


class Eagle3ChunkTest(unittest.TestCase):
    def run_pass(self, chunk, keep=None):
        model = tiny_eagle3()
        if keep is not None:
            model.layers = [model.midlayer]
            turn_draft_attention(model)
            model.turn_keep = keep
        chunk_eagle3_prefill(model, chunk)
        torch.manual_seed(1)
        hidden, ids = torch.randn(1, 13, 96), torch.randint(1, 97, (1, 13))
        with torch.no_grad():
            out, cache = model(hidden, input_ids=ids, use_cache=True)
            more, _ = model(torch.randn(1, 2, 96), input_ids=torch.randint(1, 97, (1, 2)), past_key_values=cache, use_cache=True)
        return out, more

    def test_chunked_first_pass_equals_single_pass(self):
        a, a2 = self.run_pass(64)
        for chunk in (1, 4, 5):
            b, b2 = self.run_pass(chunk)
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(a2, b2, atol=1e-5, rtol=1e-5)

    def test_chunked_turn_mask_equals_single_pass(self):
        keep = torch.tensor([True, True, False, False, True, False, True, True, True, False, True, True, True])
        a, a2 = self.run_pass(64, keep)
        b, b2 = self.run_pass(4, keep)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(a2, b2, atol=1e-5, rtol=1e-5)
        c, _ = self.run_pass(64)
        self.assertFalse(torch.allclose(a[0, -1], c[0, -1]))  # the mask does change what the last row sees


if __name__ == '__main__':
    unittest.main()
