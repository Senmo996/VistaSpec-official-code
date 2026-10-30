"""Synthetic local retrieval and image observations; never read benchmark tasks."""
from datetime import datetime
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import time
import unittest
import subprocess
import sys
from unittest import mock

import numpy as np
from PIL import Image


class FakeEmbedder:
    metadata = {"model_revision": "synthetic", "dimension": 3, "dtype": "float32"}

    def __init__(self):
        self.inputs = []

    def encode(self, items):
        self.inputs.extend(items)
        vectors = []
        for item in items:
            if "image" in item:
                vectors.append([0, 1, 0] if Path(item["image"]).name == "a.png" else [1, 0, 0])
            else:
                vectors.append([0, 1, 0] if item["text"] == "second" else [1, 0, 0])
        return np.array(vectors, dtype=np.float32)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1] / "outputs" / "tmp" / "smoke"
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(
            prefix=datetime.now().strftime("%Y%m%d-%H%M%S-interlv-retrieval-unit-"), dir=base)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        for name, color in (("a.png", "red"), ("b.png", "blue")):
            Image.new("RGB", (16, 16), color).save(self.images / name)
        self.rows = []
        for i, (text, image) in enumerate((("first" * 100, "a.png"), ("second", "b.png"), ("third", ""))):
            reference = "data/image/" + image if image else ""
            self.rows.append({"id": str(i), "qid": "fixture-" + str(i), "text": text,
                              "image_path": reference, "local_image_path": reference})
        self.kb = self.root / "kb.jsonl"
        self.kb.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        self.output = self.root / "index"
        self.embedder = FakeEmbedder()

    def module(self):
        path = Path(__file__).resolve().parents[1] / "sdbench" / "interlv_retrieval.py"
        self.assertTrue(path.exists(), "local InterLV retrieval module is missing")
        return importlib.import_module("sdbench.interlv_retrieval")

    def build(self):
        module = self.module()
        manifest = module.build_index(self.kb, self.images, self.output,
                                      embedder=self.embedder, batch_size=2)
        return module, manifest, module.LocalIndex(self.output, kb_file=self.kb,
                                                  image_root=self.images, embedder=self.embedder)

    def test_complete_index_ranks_all_rows_and_preserves_original_blank(self):
        module, manifest, index = self.build()
        self.assertTrue(manifest["ready"])
        self.assertEqual(manifest["row_count"], 3)
        self.assertEqual(manifest["assets"]["original_blank"], 1)
        image_vectors = np.load(self.output / "image_vectors.npy", allow_pickle=False)
        self.assertEqual(image_vectors.shape, (3, 3))
        np.testing.assert_array_equal(image_vectors[2], [0, 0, 0])
        self.assertEqual([row["row_index"] for row in index.text_search("first")], [0, 2])
        self.assertEqual([row["row_index"] for row in index.text_to_image_search("first")], [1, 0])
        self.assertEqual([row["row_index"] for row in index.image_search(self.images / "a.png")], [0, 1])
        self.assertEqual(len(self.embedder.inputs), 8)
        for name in ("records.jsonl", "text_vectors.npy", "image_vectors.npy"):
            self.assertEqual(manifest["files"][name], hashlib.sha256((self.output / name).read_bytes()).hexdigest())

    def test_missing_image_prevents_model_load_and_output_creation(self):
        module = self.module()
        (self.images / "a.png").unlink()
        factory = mock.Mock(side_effect=AssertionError("model should not load"))
        with self.assertRaises(ValueError):
            module.build_index(self.kb, self.images, self.output, embedder_factory=factory)
        factory.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_existing_output_never_overwritten(self):
        module, _, _ = self.build()
        before = (self.output / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            module.build_index(self.kb, self.images, self.output, embedder=self.embedder)
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)

    def test_invalid_embeddings_do_not_create_ready_manifest(self):
        module = self.module()
        for vectors in (np.zeros((2, 3)), np.full((2, 3), np.nan), np.ones((1, 3))):
            embedder = FakeEmbedder()
            embedder.encode = lambda items, v=vectors: v
            output = self.root / ("bad-" + str(len(list(self.root.glob("bad-*")))))
            with self.assertRaises(ValueError):
                module.build_index(self.kb, self.images, output, embedder=embedder, batch_size=2)
            self.assertFalse((output / "manifest.json").exists())

    def test_load_rejects_file_corruption_source_changes_and_image_changes(self):
        module, manifest, _ = self.build()
        vector_path = self.output / "text_vectors.npy"
        original = vector_path.read_bytes()
        vector_path.write_bytes(original + b"corruption")
        with self.assertRaises(ValueError):
            module.LocalIndex(self.output, kb_file=self.kb, image_root=self.images, embedder=self.embedder)
        vector_path.write_bytes(original)
        Image.new("RGB", (16, 16), "green").save(self.images / "a.png")
        with self.assertRaises(ValueError):
            module.LocalIndex(self.output, kb_file=self.kb, image_root=self.images, embedder=self.embedder)

    def test_manifest_source_coverage_and_embedding_config_are_checked(self):
        module, manifest, _ = self.build()
        for key, value in (("row_count", 2), ("ready", False), ("kb_sha256", "bad")):
            changed = {**manifest, key: value}
            (self.output / "manifest.json").write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                module.LocalIndex(self.output, kb_file=self.kb, image_root=self.images, embedder=self.embedder)
        (self.output / "manifest.json").write_text(json.dumps(manifest))
        embedder = FakeEmbedder()
        embedder.metadata = {**embedder.metadata, "model_revision": "different"}
        with self.assertRaises(ValueError):
            module.LocalIndex(self.output, kb_file=self.kb, image_root=self.images, embedder=embedder)

    def test_query_vectors_must_be_finite_nonzero_and_dimension_matched(self):
        _, _, index = self.build()
        for vector in (np.zeros((1, 3)), np.ones((1, 4)), np.full((1, 3), np.inf)):
            self.embedder.encode = lambda items, v=vector: v
            with self.assertRaises(ValueError):
                index.text_search("query")

    def test_tools_return_real_images_handles_and_deduplicate_full_history(self):
        module, _, index = self.build()
        tools = module.ToolExecutor(index)
        observation = tools({"action": "local_text_search", "query": "first"}, 5)
        images = [block for block in observation["content"] if block["type"] == "image"]
        self.assertEqual(len(images), 1)
        self.assertEqual(Path(images[0]["path"]), self.images / "a.png")
        metadata = json.loads(observation["content"][0]["text"])
        self.assertEqual(metadata["results"][0]["image_handle"], "kb_1")
        self.assertEqual(len(metadata["results"][0]["text"]), 400)
        followup = tools({"action": "local_image_search", "image": "kb_1"}, 5)
        self.assertEqual(len([b for b in followup["content"] if b["type"] == "image"]), 1)
        repeated = tools({"action": "local_text_search", "query": "first"}, 5)
        self.assertFalse(any(b["type"] == "image" for b in repeated["content"]))
        self.assertEqual(tools.stats["calls"], 3)
        self.assertEqual(tools.stats["new_image_feedbacks"], 2)
        self.assertEqual(len(tools.stats["provenance"]), 2)

    def test_tool_rejects_unknown_extra_keys_unseen_handles_paths_urls_and_budget(self):
        module, _, index = self.build()
        tools = module.ToolExecutor(index, max_calls=1)
        actions = [
            {"action": "search_web", "query": "x"},
            {"action": "local_text_search", "query": "x", "extra": 1},
            {"action": "local_text_search", "query": ""},
            {"action": "local_text_search", "query": "x" * 513},
            {"action": "local_image_search", "image": "kb_1"},
            {"action": "local_image_search", "image": str(self.images / "a.png")},
            {"action": "local_image_search", "image": "https://invalid/a.png"},
        ]
        for action in actions:
            with self.subTest(action=action), self.assertRaises(ValueError):
                tools(action, 5)
        self.assertEqual(tools.stats["calls"], 0)
        for budget in (0, -1, float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                tools({"action": "local_text_search", "query": "x"}, budget)
        tools({"action": "local_text_search", "query": "x"}, 5)
        with self.assertRaises(ValueError):
            tools({"action": "local_text_search", "query": "x"}, 5)

    def test_deadline_checked_after_embedding_and_before_feedback(self):
        module, _, index = self.build()
        tools = module.ToolExecutor(index)
        original = self.embedder.encode
        def slow(items):
            time.sleep(0.02)
            return original(items)
        self.embedder.encode = slow
        with self.assertRaises(TimeoutError):
            tools({"action": "local_text_search", "query": "x"}, .001)
        self.assertEqual(tools.stats["calls"], 1)
        self.assertEqual(tools.stats["new_image_feedbacks"], 0)

    def test_images_modified_after_load_are_rejected_before_feedback_or_query(self):
        module, _, index = self.build()
        tools = module.ToolExecutor(index)
        tools({"action": "local_text_search", "query": "first"}, 5)
        Image.new("RGB", (16, 16), "green").save(self.images / "a.png")
        with self.assertRaises(ValueError):
            tools({"action": "local_image_search", "image": "kb_1"}, 5)

    def test_strict_preprocessing_propagates_vision_error_and_disables_truncation(self):
        module = self.module()
        class Base:
            pass
        vision = mock.Mock(side_effect=RuntimeError("synthetic corrupt vision"))
        strict = module.strict_embedder_class(Base, vision)()
        strict.max_length = 8192
        strict.processor = mock.Mock()
        strict.processor.apply_chat_template.return_value = ["fixture"]
        with self.assertRaisesRegex(RuntimeError, "synthetic corrupt"):
            strict._preprocess_inputs([[{"role": "user", "content": []}]])
        strict.processor.assert_not_called()
        vision.side_effect = None
        vision.return_value = (None, None, {})
        strict.processor.return_value = {"input_ids": np.ones((1, 3)), "attention_mask": np.ones((1, 3))}
        strict._preprocess_inputs([])
        self.assertIs(strict.processor.call_args.kwargs["truncation"], False)
        strict.processor.return_value = {"input_ids": np.ones((1, 8193)), "attention_mask": np.ones((1, 8193))}
        with self.assertRaises(ValueError):
            strict._preprocess_inputs([])

    def test_strict_formatter_disallows_urls_video_and_invalid_local_images(self):
        module = self.module()
        class Base:
            def format_model_input(self, **kwargs):
                return kwargs
        strict = module.strict_embedder_class(Base, mock.Mock())()
        for kwargs in ({"image": "https://example.test/a.png"}, {"video": "a.mp4"},
                       {"image": str(self.root / "missing.png")}, {}, {"text": ""}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                strict.format_model_input(**kwargs)
        self.assertEqual(strict.format_model_input(image=str(self.images / "a.png"))["image"],
                         str(self.images / "a.png"))

    def test_cli_rejects_kb_subset_before_model_loading_or_destination_creation(self):
        cli = Path(__file__).resolve().parents[1] / "scripts" / "stage1/build_interlv_index.py"
        self.assertTrue(cli.exists(), "index build CLI is missing")
        result = subprocess.run([sys.executable, "-B", str(cli), "--kb-file", str(self.kb),
                                 "--image-root", str(self.images), "--output-dir", str(self.output),
                                 "--model-path", str(self.root / "nonexistent-model"),
                                 "--device", "cuda:0"], capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pinned official KB", result.stderr)
        self.assertNotIn("nonexistent-model", result.stderr)
        self.assertFalse(self.output.exists())

    def test_official_kb_gate_also_checks_full_row_and_image_counts(self):
        module = self.module()
        self.assertTrue(hasattr(module, "validate_official_kb_file"), "official KB gate is missing")
        with mock.patch.object(module, "KB_SHA256", module.sha256_file(self.kb)):
            with self.assertRaisesRegex(ValueError, "coverage"):
                module.validate_official_kb_file(self.kb)
        self.assertFalse(self.output.exists())

    def test_real_encoder_rejects_modified_pinned_source_before_model_loading(self):
        module = self.module()
        source = self.root / "src" / "models" / "qwen3_vl_embedding.py"
        source.parent.mkdir(parents=True)
        source.write_text("# modified synthetic encoder\n")
        process = mock.Mock(returncode=0, stdout=module.ENCODER_REVISION + "\n")
        with mock.patch.object(module, "OFFICIAL_ENCODER", source), \
                mock.patch("subprocess.run", return_value=process), \
                self.assertRaisesRegex(ValueError, "pinned encoder"):
            module.QwenEmbedder(self.root, device="cuda:0")

    def test_encoder_source_gate_checks_head_and_original_file(self):
        module = self.module()
        self.assertTrue(hasattr(module, "verify_encoder_source"), "encoder source gate is missing")
        self.assertEqual(module.verify_encoder_source(),
                         "0e447b6a80e05527f3fd437ab4f1617a6e7d0df102b8164348bbce787a41b267")
        process = mock.Mock(returncode=0, stdout="incorrect revision\n")
        with mock.patch("subprocess.run", return_value=process), \
                self.assertRaisesRegex(ValueError, "pinned encoder"):
            module.verify_encoder_source()

    def test_real_encoder_rejects_unpinned_weights_before_framework_loading(self):
        module = self.module()
        model = self.root / "unverified-model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        official = mock.MagicMock()
        official.Qwen3VLEmbedder = type("SyntheticOfficialBase", (), {})
        with mock.patch.dict(sys.modules, {"torch": mock.MagicMock(),
                             "_sdbench_official_qwen3_embedding": official}):
            with self.assertRaisesRegex(ValueError, "pinned model"):
                module.QwenEmbedder(model, device="cuda:0")
        official.Qwen3VLForEmbedding.from_pretrained.assert_not_called()

    def test_index_norm_corruption_rejected_even_if_payload_hash_is_updated(self):
        module, manifest, _ = self.build()
        vectors = np.load(self.output / "text_vectors.npy", allow_pickle=False)
        vectors[0] = 0
        np.save(self.output / "text_vectors.npy", vectors, allow_pickle=False)
        manifest["files"]["text_vectors.npy"] = module.sha256_file(self.output / "text_vectors.npy")
        (self.output / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "norm"):
            module.LocalIndex(self.output, kb_file=self.kb, image_root=self.images, embedder=self.embedder)


if __name__ == "__main__":
    unittest.main()
