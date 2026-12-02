"""C3 for the Gemma EAGLE-3 / DFlash drafters (sdbench/backends/gemma_return.py, scripts/method/gemma_rectifier.py), on
CPU with tiny drafters.

- With a zero rectifier the C3 proposer proposes exactly what the ReTurn (C1 + C2) proposer proposes.
- With a random rectifier, the training-time forwards (eagle3_chain, dflash_blocks) on the recorded features give the
  same draft logits as decoding: EAGLE-3 depths 1..7 of the second cycle (whose 6 accepted tokens make the teacher-
  forced chain equal the drafted one), DFlash all block positions of the second cycle.
- The attention-mass hook equals the eager attention weights of a tiny Gemma 4 text model.
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/DeepSpec'))
sys.path.insert(0, str(ROOT / 'tests'))

from sdbench.backends.gemma_return import (build_rectifier, make_c3_dflash, make_c3_eagle3, make_return_dflash,
                                           make_return_eagle3, signal_vector)
from test_gemma_return import features, proposer, tiny

SIGNALS = {'hidden_image': [0.1, 0.02, 0.3], 'hidden_text': [0.2, 0.0, 0.05]}
LAYERS = [5, 11, 17]


class FakeMass:
    def arm(self, length, groups):
        self.armed = True

    def disarm(self):
        self.armed = False

    def collect(self):
        return SIGNALS, LAYERS


def rectifier(zero):
    torch.manual_seed(3)
    net = build_rectifier(torch, 64, 6, 4)
    if not zero:
        for p in net.parameters():
            torch.nn.init.normal_(p, std=0.3)
    return net.eval()


def c3(make, base_cls, model, zero):
    p = proposer(make(base_cls), model)
    p.rectifier, p.signal_layers, p.mass = rectifier(zero), LAYERS, FakeMass()
    return p


def run(p, keep, tokens, hidden, accepted_per_cycle, g):
    """Decode cycles with fixed acceptance; returns per-cycle (start, proposal, logits) and the verified features."""
    L = len(keep)
    p.set_keep(keep, torch, 'cpu', ids=tokens[0, :L].tolist())
    pos = torch.arange(tokens.shape[1])[None]
    ctx = p._init_context(initial_output=SimpleNamespace(hidden_states=hidden), output_ids=tokens, position_ids=pos,
                          num_input_tokens=L)
    captured, cycles, start = [], [], L
    original = p.draft_model.compute_logits
    p.draft_model.compute_logits = lambda h: captured.append(original(h)) or captured[-1]
    try:
        for accepted in accepted_per_cycle:
            captured.clear()
            with torch.no_grad():
                prop = p._propose(context=ctx, output_ids=tokens, position_ids=pos, start=start)
            cand = prop.verify_input_ids
            accepted = min(accepted, cand.shape[1] - 1)
            nxt = torch.randint(5, 97, (1, 1), generator=g)
            verified = features(cand.shape[1], g)
            tokens[:, start:start + accepted + 1] = cand[:, :accepted + 1]
            tokens[:, start + accepted + 1:start + accepted + 2] = nxt
            cycles.append(dict(start=start, cand=cand, logits=torch.cat(captured, 1), accepted=accepted, verified=verified))
            v = SimpleNamespace(target_output=SimpleNamespace(hidden_states=verified), accepted_draft_tokens=accepted,
                                next_token=nxt.squeeze(1), committed_tokens=torch.cat((cand[:, 1:accepted + 1], nxt), 1))
            with torch.no_grad():
                p._update(ctx, v)
            start += accepted + 1
    finally:
        p.draft_model.compute_logits = original
    return cycles


KEEP = [True] * 3 + [False] * 3 + [True] * 2 + [False] * 2 + [True] * 4


class ZeroRectifierTest(unittest.TestCase):
    def check(self, base_cls, path, make_c3, make_return):
        model = tiny(base_cls, path)
        out = []
        for p in (c3(make_c3, base_cls, model, zero=True), proposer(make_return(base_cls), model)):
            g = torch.Generator().manual_seed(1)
            tokens = torch.randint(5, 97, (1, len(KEEP) + 40), generator=g)
            out.append(run(p, KEEP, tokens, features(len(KEEP), g), (2, 1, 3), g))
        for a, b in zip(*out):
            self.assertTrue(torch.equal(a['cand'], b['cand']))
            self.assertTrue(torch.allclose(a['logits'], b['logits'], atol=1e-5, rtol=0))

    def test_eagle3(self):
        from deepspec.eval.eagle3.evaluator import Gemma4Eagle3Evaluator
        self.check(Gemma4Eagle3Evaluator, 'models/eagle3_gemma4_12b_ttt7', make_c3_eagle3, make_return_eagle3)

    def test_dflash(self):
        from deepspec.eval.dspark.evaluator import Gemma4DSparkEvaluator
        self.check(Gemma4DSparkEvaluator, 'models/dflash_gemma4_12b_block7', make_c3_dflash, make_return_dflash)


class TrainingMatchesDecodingTest(unittest.TestCase):
    def setup(self, base_cls, path, make):
        from deepspec.modeling.dspark.common import extract_context_feature
        model = tiny(base_cls, path)
        p = c3(make, base_cls, model, zero=False)
        g = torch.Generator().manual_seed(2)
        L = len(KEEP)
        tokens = torch.randint(5, 97, (1, L + 40), generator=g)
        hidden = features(L, g)
        cycles = run(p, KEEP, tokens, hidden, (2, 6), g)
        rows = [i for i, k in enumerate(KEEP) if k]
        s = signal_vector(torch, SIGNALS)[None]

        def project(f):
            return model.project_hidden_states(f)[0] if hasattr(model, 'project_hidden_states') else model.hidden_norm(model.fc(f))[0]
        with torch.no_grad():
            prompt = project(extract_context_feature(hidden, model.target_layer_ids)[:, rows])
            gen = [project(extract_context_feature(c['verified'], model.target_layer_ids)[:, :c['accepted'] + 1]) for c in cycles]
            gen = torch.cat(gen)
            h = torch.cat([prompt, gen - p.rectifier(gen, s)])
        end = cycles[-1]['start'] + cycles[-1]['accepted'] + 2
        out = tokens[0, L:end]
        seq = torch.cat([tokens[0, rows], out])
        n_prompt = len(rows)
        tok = torch.tensor([int(tokens[0, r + 1]) for r in rows] + out[1:h.shape[0] - n_prompt + 1].tolist())
        return model, cycles, h, seq, n_prompt, tok

    def test_eagle3(self):
        from deepspec.eval.eagle3.evaluator import Gemma4Eagle3Evaluator
        from scripts.method.gemma_rectifier import eagle3_chain
        model, cycles, h, seq, n_prompt, tok = self.setup(Gemma4Eagle3Evaluator, 'models/eagle3_gemma4_12b_ttt7', make_c3_eagle3)
        c = cycles[1]
        self.assertEqual(c['accepted'], 6)
        anchor = n_prompt - 1 + cycles[0]['accepted'] + 1  # row of the token before cycle 2's root
        with torch.no_grad():
            res = eagle3_chain(model, h, seq, n_prompt, tok, depth=7)
        r = (seq.new_tensor(range(h.shape[0])) >= n_prompt - 1).nonzero().ravel()
        i = int((r == anchor).nonzero())
        for k, (logits, target, valid) in enumerate(res):
            self.assertTrue(bool(valid[i]), k)
            self.assertTrue(torch.allclose(logits[i], c['logits'][0, k], atol=1e-4, rtol=0), k)

    def test_dflash(self):
        from deepspec.eval.dspark.evaluator import Gemma4DSparkEvaluator
        from scripts.method.gemma_rectifier import dflash_blocks
        model, cycles, h, seq, n_prompt, _ = self.setup(Gemma4DSparkEvaluator, 'models/dflash_gemma4_12b_block7', make_c3_dflash)
        for c, anchor in ((cycles[0], n_prompt), (cycles[1], n_prompt + cycles[0]['accepted'] + 1)):
            with torch.no_grad():
                res = dflash_blocks(model, h, seq, [anchor])
            logits = torch.stack([l[0] for l, _, _ in res])
            self.assertTrue(torch.allclose(logits, c['logits'][0], atol=1e-4, rtol=0))


class MassHookTest(unittest.TestCase):
    def test_matches_eager(self):
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
        from sdbench.backends.gemma_return import GemmaHiddenAttentionMass
        cfg = Gemma4TextConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                               num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16, global_head_dim=32,
                               vocab_size=97, vocab_size_per_layer_input=97, hidden_size_per_layer_input=0,
                               layer_types=['sliding_attention', 'full_attention', 'full_attention'], sliding_window=4,
                               attention_k_eq_v=True, num_kv_shared_layers=0)
        torch.manual_seed(0)
        ids = torch.randint(5, 97, (1, 12))
        keep = torch.tensor([True] * 2 + [False] * 5 + [True] * 5)
        image = torch.zeros(12, dtype=torch.bool)
        image[3:5] = True
        groups = dict(hidden_image=image & ~keep, hidden_text=~image & ~keep)
        cfg._attn_implementation = 'eager'
        model = Gemma4TextModel(cfg).eval()
        with torch.no_grad():
            eager = model(input_ids=ids, output_attentions=True).attentions
        model.config._attn_implementation = 'sdpa'
        for layer in model.layers:
            layer.self_attn.config._attn_implementation = 'sdpa'
        mass = GemmaHiddenAttentionMass(torch).install()
        try:
            mass.arm(12, groups)
            with torch.no_grad():
                model(input_ids=ids)
            signals, layers = mass.collect()
        finally:
            mass.uninstall()
        self.assertEqual(layers, [1, 2])
        for j, layer in enumerate(layers):
            w = eager[layer][0, :, -1].float().mean(0)
            for name in ('hidden_image', 'hidden_text'):
                self.assertAlmostEqual(signals[name][j], float(w[groups[name]].sum()), places=5)


if __name__ == '__main__':
    unittest.main()
