"""CPU checks for the pinned Qwen3.5 hybrid cache and multimodal prefix identity."""
from types import SimpleNamespace
import unittest

import torch
from transformers.cache_utils import DynamicLayer, LinearAttentionLayer

from scripts.method.qwen35_history import RolloutHistory


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.history = RolloutHistory()
        self.request = dict(task_id='sokoban-dev', turn_id=3, cache_namespace='full')
        self.history.begin(self.request, 'sokoban', 'dflash')
        self.ids = torch.arange(5).reshape(1, 5)
        self.pos = self.ids.unsqueeze(0).repeat(3, 1, 1)
        self.image_key = ('original-digest', 64, 64)
        self.grid = torch.tensor([[1, 4, 4]])
        self.pixels = [torch.ones((16, 2))]
        self.features = [torch.ones((1, 4, 3))]

    def checkpoint(self):
        attn, linear = DynamicLayer(), LinearAttentionLayer()
        x = torch.ones((1, 1, 4, 2))
        attn.update(x, x)
        linear.update_conv_state(torch.ones((1, 2, 4)), conv_kernel_size=3)
        linear.update_recurrent_state(torch.ones((1, 2, 2)))
        self.encode(self.image_key)
        self.history.save(SimpleNamespace(layers=[attn, linear]), self.ids[:, :4], self.pos[..., :4], self.features)
        attn.update(x, x)
        linear.update_conv_state(torch.zeros((1, 2, 3)))
        linear.update_recurrent_state(torch.zeros((1, 2, 2)))

    def encode(self, key):
        self.history.image_features([key], self.pixels, self.grid, lambda pixels, grid: pixels)

    def next_turn(self, **changes):
        self.history.begin({**self.request, 'turn_id':4, **changes}, 'sokoban', 'dflash')

    def test_snapshot_survives_later_generation(self):
        self.checkpoint()
        self.next_turn()
        self.encode(self.image_key)
        restored = SimpleNamespace(layers=[])
        features = self.history.restore(restored, self.ids, self.pos)
        self.assertEqual((self.history.reused, self.history.vision_hits), (4, 1))
        self.assertTrue(torch.equal(features[0], self.features[0]))
        attn, linear = restored.layers
        self.assertEqual(attn.get_seq_length(), 4)
        self.assertTrue(torch.all(linear.conv_states[0] == 1))
        self.assertTrue(torch.all(linear.recurrent_states[0] == 1))

    def test_tokens_positions_and_screenshot_each_invalidate_prefix(self):
        for changed in ('tokens', 'positions', 'image'):
            with self.subTest(changed=changed):
                self.checkpoint()
                self.next_turn()
                key = ('new-digest', 64, 64) if changed == 'image' else self.image_key
                self.encode(key)
                ids, pos = self.ids.clone(), self.pos.clone()
                if changed == 'tokens':
                    ids[0, 2] += 1
                if changed == 'positions':
                    pos[2, 0, 1] += 1
                cache = SimpleNamespace(layers=[])
                self.assertEqual(self.history.restore(cache, ids, pos), [])
                self.assertEqual((self.history.reused, cache.layers), (0, []))
                self.history.begin(self.request, 'sokoban', 'dflash')

    def test_skip_or_new_scope_drops_vision_and_prompt(self):
        for turn, task, namespace, bench, method in [
                (5, 'sokoban-dev', 'full', 'sokoban', 'dflash'),
                (4, 'other-task', 'full', 'sokoban', 'dflash'),
                (4, 'sokoban-dev', 'other', 'sokoban', 'dflash'),
                (4, 'sokoban-dev', 'full', 'crafter', 'dflash'),
                (4, 'sokoban-dev', 'full', 'sokoban', 'ar')]:
            with self.subTest(turn=turn, task=task, namespace=namespace, bench=bench, method=method):
                self.history.begin(self.request, 'sokoban', 'dflash')
                self.checkpoint()
                self.history.begin(dict(task_id=task, turn_id=turn, cache_namespace=namespace), bench, method)
                self.assertIsNone(self.history.checkpoint)
                self.assertEqual(self.history.vision, {})
