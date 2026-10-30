"""Finite paired-GPU validation using actual random Qwen target/draft layers."""
import unittest

from tests.test_msd_tiny_models import TinyMsdInference


class PairedMsdInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        if torch.cuda.device_count() != 2:
            raise RuntimeError("Select exactly two GPUs for this placement smoke")
        TinyMsdInference.setUpClass()
        from sdbench.backends.qwen_placement import QwenTwoDevicePlacement
        cls.torch = torch
        cls.native, cls.custom = TinyMsdInference.native, TinyMsdInference.custom
        cls.native.device = cls.custom.device = torch.device("cuda:0")
        cls.native.target.to("cuda:0")
        cls.custom.placement = QwenTwoDevicePlacement(cls.custom.target, 1)
        cls.custom.draft.to("cuda:0")
        cls.custom.draft.init_tree()
        cls.custom.placement.bind_forward(cls.custom.model)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    @classmethod
    def tearDownClass(cls):
        TinyMsdInference.tearDownClass()

    def inputs(self, images):
        return {k: v.to("cuda:0") for k, v in TinyMsdInference.inputs(self, images).items()}

    def test_paired_ar_msd_and_forced_viskip_match_single_native(self):
        for images in (0, 1, 2):
            for method in ("msd", "msd_vskip"):
                with self.subTest(images=images, method=method):
                    TinyMsdInference.check_outputs(self, images, method, threshold=0.0)
        self.assertEqual([str(b.device) for b in self.custom.cache_storage], ["cuda:0", "cuda:1"])

    def test_idle_cache_release_preserves_parameters_and_next_request(self):
        target, draft = self.custom.target, self.custom.draft
        expected = TinyMsdInference.check_outputs(self, 2)[0]
        self.custom.release_idle_resources()
        self.assertFalse(hasattr(self.custom, "cache_storage"))
        self.assertIs(self.custom.target, target)
        self.assertIs(self.custom.draft, draft)
        self.assertEqual(expected, TinyMsdInference.check_outputs(self, 2)[0])
