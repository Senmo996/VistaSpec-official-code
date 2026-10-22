"""Synthetic projection equivalence, independent image batches and durable stages."""
import copy
import importlib.util
import json
import unittest
import numpy as np
torch = __import__('torch') if importlib.util.find_spec('torch') else None
from tests import test_interlv_retrieval as fixtures
from sdbench import interlv_retrieval as retrieval


@unittest.skipIf(torch is None, 'projection checks require the retriever Torch environment')
class ProjectionTests(unittest.TestCase):
    def setUp(self):
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original_threads)
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def patch(self, bias=True):
        class Patch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.in_channels, self.embed_dim = 3, 5
                self.temporal_patch_size, self.patch_size = 2, 4
                self.proj = torch.nn.Conv3d(3, 5, (2, 4, 4), stride=(2, 4, 4), bias=bias)

            def forward(self, x):
                return self.proj(x.view(-1, 3, 2, 4, 4).to(self.proj.weight.dtype)).view(-1, 5)
        return Patch().double()

    def install(self, patch):
        self.assertTrue(hasattr(retrieval, 'install_linear_patch_projection'),
                        'bounded single-patch linear projection adapter missing')
        retrieval.install_linear_patch_projection(patch)

    def test_projection_preserves_values_shape_and_parameters(self):
        for bias in (True, False):
            original = self.patch(bias)
            fast = copy.deepcopy(original)
            weight = fast.proj.weight
            self.install(fast)
            for count in (1, 7):
                x = torch.randn(count, 96, dtype=torch.float64)
                torch.testing.assert_close(fast(x), original(x), rtol=1e-12, atol=1e-12)
            self.assertIs(fast.proj.weight, weight)
            self.assertEqual(fast.state_dict().keys(), original.state_dict().keys())

    def test_projection_preserves_input_dtype_conversion(self):
        original = self.patch().float()
        fast = copy.deepcopy(original)
        self.install(fast)
        x = torch.randn(7, 96, dtype=torch.float64)
        self.assertEqual(fast(x).dtype, torch.float32)
        torch.testing.assert_close(fast(x), original(x), rtol=1e-5, atol=1e-6)

    def test_rejects_geometry_that_is_not_a_single_patch_projection(self):
        for field, value in [('stride', (1, 4, 4)), ('padding', (1, 0, 0)),
                             ('dilation', (2, 1, 1)), ('groups', 3)]:
            patch = self.patch()
            setattr(patch.proj, field, value)
            self.assertTrue(hasattr(retrieval, 'install_linear_patch_projection'))
            with self.assertRaises(ValueError):
                retrieval.install_linear_patch_projection(patch)


class BatchingTests(unittest.TestCase):
    setUp = fixtures.RetrievalTests.setUp

    def test_image_batches_are_independent_of_text_batches(self):
        calls = []
        class Encoder(fixtures.FakeEmbedder):
            def encode(self, items):
                calls.append((next(iter(items[0])), len(items)))
                return super().encode(items)
        retrieval.build_index(self.kb, self.images, self.output,
                              embedder=Encoder(), batch_size=1, image_batch_size=1120)
        self.assertEqual(calls, [('text', 1), ('text', 1), ('text', 1), ('image', 2)])

    def test_text_stage_survives_image_failure_without_ready_manifest(self):
        class Encoder(fixtures.FakeEmbedder):
            def encode(self, items):
                if 'image' in items[0]:
                    raise RuntimeError('synthetic image failure')
                return super().encode(items)
        with self.assertRaisesRegex(RuntimeError, 'synthetic image failure'):
            retrieval.build_index(self.kb, self.images, self.output,
                                  embedder=Encoder(), batch_size=2)
        self.assertTrue((self.output / 'text_vectors.npy').is_file(), 'text vectors must persist before images')
        stage = json.loads((self.output / 'text-stage.json').read_text())
        self.assertFalse(stage['ready'])
        self.assertEqual(stage['row_count'], 3)
        self.assertEqual(stage['text_vectors_sha256'], retrieval.sha256_file(self.output / 'text_vectors.npy'))
        self.assertEqual(stage['kb_sha256'], retrieval.sha256_file(self.kb))
        self.assertFalse((self.output / 'manifest.json').exists())
        self.assertEqual(np.load(self.output / 'text_vectors.npy').shape, (3, 3))


if __name__ == '__main__':
    unittest.main()
