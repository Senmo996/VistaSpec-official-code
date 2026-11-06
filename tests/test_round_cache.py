"""Cross-turn isolation and actual tiny Qwen/HiViS cached inference."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
from sdbench.backends.round_cache import RoundCache, safe_prefix
from test_hivis_long import TinyHivisInference


class CacheIdentity(unittest.TestCase):
    def test_image_changes_partial_spans_and_positions(self):
        old = dict(ids=[1, 2, 9, 9, 4, 5], positions=[[i]*3 for i in range(6)], spans=[(2, 4, 'a')])
        self.assertEqual(safe_prefix(old, **old), 5)
        new = deepcopy(old)
        new['spans'] = [(2, 4, 'b')]
        self.assertEqual(safe_prefix(old, **new), 1)
        new = deepcopy(old)
        new['positions'][3][0] += 1
        self.assertEqual(safe_prefix(old, **new), 1)
        new['spans'] = []
        self.assertEqual(safe_prefix(old, **new), 1)

    def test_namespace_task_reset_and_rewind(self):
        cache = RoundCache()
        request = dict(benchmark='test', task_id='a', turn_id=0, cache_namespace='full')
        full = cache.begin(request)
        full['target'] = 123
        cache.begin(dict(request, cache_namespace='other'))['target'] = 456
        self.assertEqual(cache.begin(dict(request, turn_id=1))['target'], 123)
        self.assertNotIn('target', cache.begin(dict(request, turn_id=1)))
        self.assertEqual(cache.begin(dict(request, turn_id=2, cache_namespace='other'))['target'], 456)
        self.assertNotIn('target', cache.begin(dict(request, task_id='b')))
        with self.assertRaises(ValueError):
            cache.begin(dict(request, turn_id=True))


class CachedTinyInference(unittest.TestCase):
    setUpClass = classmethod(TinyHivisInference.setUpClass.__func__)
    tearDownClass = classmethod(TinyHivisInference.tearDownClass.__func__)
    inputs = TinyHivisInference.inputs

    def test_three_turns_generated_prefix_and_forced_viskip(self):
        torch, b = self.torch, self.custom
        generation = dict(max_new_tokens=7, eos_token_ids=[], suppress_tokens=[151652,151653,151655,151656])
        for method in ('ar', 'hivis', 'hivis_vskip'):
            for shared in (False, True):
                with self.subTest(method=method, identical_embeddings=shared), torch.inference_mode():
                    if shared:
                        b.draft.embed_tokens.weight.copy_(b.target.model.embed_tokens.weight)
                    b._draft_embeddings_match = shared
                    b.config.update(method=method, cross_turn_cache=True, visual_attn_threshold=0.0)
                    b.round_cache = RoundCache()
                    b._round_image_keys = ['image0', 'image1']
                    inputs = self.inputs(2)
                    for turn in range(3):
                        b.round_cache.begin(dict(benchmark='tiny', task_id='a', turn_id=turn))
                        operation = b._run_ar if method == 'ar' else b._run_speculative
                        actual = operation(inputs, generation)
                        stats = dict(b.round_cache.stats)
                        b.release_idle_resources()
                        b.config['cross_turn_cache'] = False
                        expected = operation(inputs, generation)
                        b.release_idle_resources()
                        b.config['cross_turn_cache'] = True
                        self.assertEqual(actual[:2], expected[:2])
                        if turn:
                            self.assertGreater(stats['target_reused_generated_tokens'], 0)
                            self.assertGreater(stats['target_reused_tokens'], 0)
                            self.assertEqual(stats['vision_cache_hits'], 2)
                            if method != 'ar':
                                self.assertGreater(stats['draft_reused_tokens'], 0)
                        else:
                            self.assertEqual(stats['target_reused_tokens'], 0)
                        suffix = torch.tensor([actual[0] + [17, 18]])
                        inputs['input_ids'] = torch.cat((inputs['input_ids'], suffix), dim=1)
                        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
                    b.round_cache.clear()
                    b.config['cross_turn_cache'] = False


if __name__ == '__main__':
    unittest.main()
