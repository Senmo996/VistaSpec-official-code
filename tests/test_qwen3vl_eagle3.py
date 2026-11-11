"""CPU checks for the Qwen3-VL target loop and the EAGLE-3 drafter (needs envs/gemma: transformers>=4.57).

Run: PYTHONPATH=. envs/gemma/bin/python -m unittest tests.test_qwen3vl_eagle3
"""
import unittest

import torch

from sdbench.backends.eagle3_draft import Eagle3Draft, evaluate_greedy
from sdbench.backends.qwen3vl_eagle3 import Qwen3VLEagle3Backend

torch.manual_seed(0)
DRAFT = dict(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=48,
             rms_norm_eps=1e-6, num_hidden_layers=1, vocab_size=97, draft_vocab_size=40, rope_theta=5e6,
             rope_scaling=dict(mrope_interleaved=True, mrope_section=[2, 1, 1], rope_type='default'))


def tiny_target():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    config = Qwen3VLConfig(
        text_config=dict(hidden_size=32, intermediate_size=48, num_hidden_layers=5, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=8, vocab_size=97, rope_theta=5e6,
                         rope_scaling=dict(mrope_interleaved=True, mrope_section=[2, 1, 1], rope_type='default')),
        vision_config=dict(depth=2, hidden_size=16, intermediate_size=24, num_heads=2, out_hidden_size=32,
                           deepstack_visual_indexes=[0, 1], patch_size=4, spatial_merge_size=2, temporal_patch_size=2,
                           num_position_embeddings=16),
        image_token_id=90, vision_start_token_id=91, vision_end_token_id=92)
    config._attn_implementation = 'eager'
    config.text_config._attn_implementation = 'eager'
    return Qwen3VLForConditionalGeneration(config).float().eval()


def bare_backend(model, aux=(2, 3, 5)):
    b = Qwen3VLEagle3Backend.__new__(Qwen3VLEagle3Backend)
    b.torch, b.device, b.target = torch, torch.device('cpu'), model
    b.language = b.target_decoder = model.model.language_model
    b.layer_devices = [b.device] * len(b.language.layers)
    b.dtype = torch.float32
    b.config = dict(aux_layers=list(aux))
    return b


class TargetLoopTest(unittest.TestCase):
    def test_matches_hugging_face_with_deepstack_and_chunks(self):
        model = tiny_target()
        b = bare_backend(model)
        n, img = 14, [4, 5, 6, 7]
        ids = torch.randint(0, 80, (1, n))
        ids[0, img] = 90
        embeds = b.language.embed_tokens(ids)
        mask = ids == 90
        embeds = embeds.clone()
        embeds[mask] = torch.randn(len(img), 32)
        deep = [torch.randn(len(img), 32), torch.randn(len(img), 32)]
        pos = torch.arange(n)[None, None].expand(3, 1, n).clone()
        pos[1, 0, img] = torch.tensor([4, 4, 5, 5])  # a 2x2 grid
        pos[2, 0, img] = torch.tensor([4, 5, 4, 5])
        with torch.no_grad():
            ref = b.language(inputs_embeds=embeds, position_ids=pos, visual_pos_masks=mask,
                             deepstack_visual_embeds=deep, output_hidden_states=True, return_dict=True)
            b.cache_storage = [torch.empty(2, 1, 2, 32, 8) for _ in b.language.layers]
            outs, auxes, counts = [], [], [0] + mask[0].long().cumsum(0).tolist()
            for begin in range(0, n, 5):  # chunked prefill
                end = min(begin + 5, n)
                vis = dict(mask=mask[0, begin:end], deepstack=[d[counts[begin]:counts[end]] for d in deep])
                h, aux = b._forward(embeds[:, begin:end], pos[..., begin:end], begin, visual=vis, capture=True)
                outs.append(h)
                auxes.append(aux)
        torch.testing.assert_close(torch.cat(outs, 1), ref.last_hidden_state, atol=1e-5, rtol=1e-5)
        hs = ref.hidden_states
        expect = torch.cat([hs[2], hs[3], hs[5]], dim=-1)
        # HF's last tuple entry is the normed output, so compare the raw last layer only through the final state
        torch.testing.assert_close(torch.cat(auxes, 1)[..., :64], expect[..., :64], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b.language.norm(torch.cat(auxes, 1)[..., 64:]), expect[..., 64:], atol=1e-5, rtol=1e-5)

    def test_tree_mask_equals_path_forward(self):
        model = tiny_target()
        b = bare_backend(model)
        ids = torch.randint(0, 80, (1, 6))
        pos = torch.arange(6)[None, None].expand(3, 1, 6)
        with torch.no_grad():
            b.cache_storage = [torch.empty(2, 1, 2, 16, 8) for _ in b.language.layers]
            b._forward(b.language.embed_tokens(ids), pos, 0)
            # tree: 0 -> 1 -> 3, 0 -> 2
            tree = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]], dtype=torch.float)[None, None]
            depth = torch.tensor([0, 1, 1, 2])
            tokens = torch.randint(0, 80, (1, 4))
            h_tree, _ = b._forward(b.language.embed_tokens(tokens), (depth + 6)[None, None].expand(3, 1, 4), 6, tree_mask=tree)
            path = tokens[:, [0, 1, 3]]
            h_path, _ = b._forward(b.language.embed_tokens(path), (torch.arange(3) + 6)[None, None].expand(3, 1, 3), 6)
        torch.testing.assert_close(h_tree[0, [0, 1, 3]], h_path[0], atol=1e-5, rtol=1e-5)


class DraftTest(unittest.TestCase):
    def setUp(self):
        self.embed = torch.nn.Embedding(97, 32)
        self.draft = Eagle3Draft(DRAFT, self.embed, total_token=12, depth=3, top_k=3, chunk=4).eval()
        for p in self.draft.parameters():
            torch.nn.init.normal_(p, std=0.3)
        self.draft.d2t.copy_(torch.arange(40) * 2 - torch.arange(40))  # draft id i -> target id 2i

    def begin(self, P=6):
        pos = torch.arange(P)[None].expand(3, -1).clone()
        pos[1, 2:4] = 1  # image-like rows
        self.draft.begin(64, pos, delta=-1)

    def test_positions(self):
        self.begin()
        self.assertEqual(self.draft.positions(4, 4)[:, 2:].tolist(), [[5, 6]] * 3)
        self.assertEqual(self.draft.positions(1, 3)[1].tolist(), [1, 1, 1])

    def test_rope_equal_axes_is_plain_rope(self):
        cos, _ = self.draft.rope(torch.tensor([7, 9])[None].expand(3, -1))
        f = torch.tensor([7, 9])[:, None].float() * self.draft.inv_freq
        torch.testing.assert_close(cos, torch.cat((f, f), -1).cos())

    def test_chunked_extend_equals_single_pass(self):
        feats, toks = torch.randn(9, 96), torch.randint(0, 97, (9,))
        with torch.no_grad():
            self.begin()
            a = self.draft.extend(feats, toks)
            self.draft.chunk = 64
            self.begin()
            b = self.draft.extend(feats, toks)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    def test_tree_structure_and_cache_untouched(self):
        feats, toks = torch.randn(6, 96), torch.randint(0, 97, (6,))
        with torch.no_grad():
            self.begin()
            tokens, retrieve, mask, depth = self.draft.propose(feats, toks)
            self.assertEqual(self.draft.length, 6)
            more = self.draft.extend(torch.randn(2, 96), torch.randint(0, 97, (2,)))
        self.assertEqual(tokens.shape, (1, 12))
        self.assertEqual(int(tokens[0, 0]), int(toks[-1]))
        self.assertTrue(all(t % 2 == 0 for t in tokens[0, 1:].tolist()))  # every proposal mapped through d2t
        for path in retrieve.tolist():
            nodes = [i for i in path if i >= 0]
            self.assertEqual(nodes[0], 0)
            for d, node in enumerate(nodes):
                self.assertEqual(int(depth[node]), d)
                self.assertEqual(set(torch.nonzero(mask[0, 0, node]).view(-1).tolist()), set(nodes[:d + 1]))
        self.assertEqual(more.shape, (32,))

    def test_column_bias_hides_rows(self):
        feats, toks = torch.randn(7, 96), torch.randint(0, 97, (7,))
        changed = feats.clone()
        changed[2] += 5.0
        outs = []
        with torch.no_grad():
            for f in (feats, changed):
                self.begin(P=7)
                self.draft.column_bias = torch.tensor([0, 0, torch.finfo(torch.float32).min, 0, 0, 0, 0])
                self.draft.chunk = 64
                outs.append(self.draft.extend(f, toks))
        torch.testing.assert_close(outs[0], outs[1], atol=1e-5, rtol=1e-5)

    def test_rectifier_scope_generated(self):
        b = Qwen3VLEagle3Backend.__new__(Qwen3VLEagle3Backend)
        b.torch = torch
        r = dict(down=torch.randn(4, 32), up=torch.randn(32, 4), scale=torch.randn(2, 32), bias=torch.randn(2, 32), scope='generated', gain=1.0)
        b._rectifier, b._rectify_context = r, (1, 3, 10)
        h = torch.randn(5, 32)
        self.assertTrue(torch.equal(b._rectify(h, 4), h))  # prompt rows untouched
        normed = torch.nn.functional.layer_norm(h, (32,))
        expect = h - ((normed @ r['down'].T) @ r['up'].T + __import__('math').log1p(3) * r['scale'][1] + r['bias'][1])
        torch.testing.assert_close(b._rectify(h, 10), expect)

    def test_crafter_has_its_own_calibration_key(self):
        from sdbench.backends.agent_draft import benchmark_key
        self.assertEqual(benchmark_key(dict(benchmark='balrog-stage2', task_id='crafter-s20261108')), 'crafter')
        self.assertEqual(benchmark_key(dict(benchmark='balrog-stage2', task_id='balrog2-x')), 'balrog')
        self.assertEqual(benchmark_key(dict(benchmark='gui-odyssey', task_id='gui-odyssey-1')), 'gui-odyssey')

    def test_greedy_acceptance(self):
        logits = torch.full((2, 3, 5), -1.0)
        logits[1, 0, 3] = logits[1, 1, 4] = logits[1, 2, 0] = 5.0
        best, accepted, nxt = evaluate_greedy(logits, torch.tensor([[1, 2, 2], [1, 3, 4]]))
        self.assertEqual((best, accepted, int(nxt.argmax())), (1, 2, 0))


if __name__ == '__main__':
    unittest.main()
