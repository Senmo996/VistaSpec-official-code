"""Check that explicit Gemma precision reaches both actual model loaders."""
import importlib.util
import unittest
from unittest.mock import MagicMock, patch

COMPLETE = {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": [], "error_msgs": []}

@unittest.skipIf(importlib.util.find_spec("torch") is None, "Gemma environment required")
class GemmaPrecisionTest(unittest.TestCase):
    def test_actual_local_template_preserves_native_reasoning_images_and_open_continuation(self):
        from pathlib import Path
        from PIL import Image
        from transformers import AutoProcessor
        from sdbench.agent import THOUGHT_OPEN, THOUGHT_CLOSE
        from sdbench.backends.gemma import render_tool_observations
        from sdbench.gemma_agent import assistant_message, tool_schemas
        target_path = Path(__file__).resolve().parents[1] / "models/gemma-4-12B-it"
        if not (target_path / "chat_template.jinja").is_file():
            self.skipTest("local Gemma processor asset is not available")
        processor = AutoProcessor.from_pretrained(target_path, local_files_only=True)
        schemas = tool_schemas(["bash", "finish"])
        options = {"tools": schemas, "enable_thinking": True, "preserve_thinking": True,
                   "add_generation_prompt": True}
        messages = [{"role": "user", "content": [{"type": "text", "text": "Synthetic fixture."},
                     {"type": "image", "image": Image.new("RGB", (32, 32), "red")}]}]
        initial = processor.apply_chat_template(messages, tokenize=False, **options)
        self.assertTrue(initial.endswith("<|turn>model\n"))
        self.assertIn("<|tool>", initial)
        raw = THOUGHT_OPEN + "First exact synthetic reasoning.\n " + THOUGHT_CLOSE + '<|tool_call>call:bash{command:<|"|>synthetic<|"|>}<tool_call|>'
        assistant, _ = assistant_message(raw, "first")
        messages += [assistant, {"role": "tool", "name": "bash", "tool_call_id": "first", "content": [
            {"type": "text", "text": "Synthetic feedback."},
            {"type": "image", "image": Image.new("RGB", (32, 32), "blue")},
            {"type": "image", "image": Image.new("RGB", (32, 32), "green")}]}]
        messages, converted = render_tool_observations(messages, native_tool_protocol=True)
        prompt = processor.apply_chat_template(messages, tokenize=False, **options)
        self.assertEqual(converted, [])
        self.assertTrue(prompt.endswith(THOUGHT_OPEN))
        self.assertIn(assistant["reasoning"], prompt)
        self.assertEqual(prompt.count("call:bash{"), 1)
        self.assertEqual(prompt.count("<|image|>"), 3)
        self.assertNotIn("Tool observation (", prompt)
        # The real multimodal processor must consume all images in original order.
        inputs = processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt",
            processor_kwargs={"padding": False, "truncation": False, "return_mm_token_type_ids": True}, **options)
        self.assertTrue({"pixel_values", "image_position_ids", "mm_token_type_ids"}.issubset(inputs))
        ids = inputs["input_ids"][0].tolist()
        self.assertTrue(processor.tokenizer.decode(ids, skip_special_tokens=False).endswith(THOUGHT_OPEN))
        continuation = "Second exact synthetic reasoning.\n" + THOUGHT_CLOSE + '<|tool_call>call:bash{command:<|"|>synthetic followup<|"|>}<tool_call|>'
        second, _ = assistant_message(continuation, "second", thought_open=True)
        messages += [second, {"role": "tool", "name": "bash", "tool_call_id": "second", "content": "Second evidence."}]
        messages, _ = render_tool_observations(messages, native_tool_protocol=True)
        final = processor.apply_chat_template(messages, tokenize=False, **options)
        self.assertIn(assistant["reasoning"], final)
        self.assertIn(second["reasoning"], final)
        self.assertTrue(final.endswith(THOUGHT_OPEN))
        self.assertEqual(final.count("call:bash{"), 2)

    def test_native_tool_protocol_requires_strict_boolean_and_thinking(self):
        from sdbench.backends.gemma import GemmaBackend
        for flag in (None, 0, 1, "false", []):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "native_tool_protocol.*boolean"):
                GemmaBackend({"native_tool_protocol": flag})
        with self.assertRaisesRegex(ValueError, "enable_thinking"):
            GemmaBackend({"native_tool_protocol": True})

    def test_native_tools_and_actual_prefix_preserved_on_all_decode_paths(self):
        import torch
        from transformers import BatchEncoding
        from sdbench.agent import THOUGHT_OPEN
        from sdbench.gemma_agent import tool_schemas
        from sdbench.backends.gemma import GemmaBackend
        messages = [{"role": "user", "content": "Synthetic question."}]
        schemas = tool_schemas(["bash", "finish"])
        for method, ar_implementation in (("ar", "native_generate"), ("ar", "explicit_cache_loop"),
                                         ("eagle3", "explicit_cache_loop"), ("dflash", "explicit_cache_loop")):
            for suffix in ("<|turn>model\n", THOUGHT_OPEN):
                backend = GemmaBackend.__new__(GemmaBackend)
                backend.torch, backend.device = torch, "cpu"
                backend.config = {"method": method, "ar_implementation": ar_implementation,
                                  "target_revision": "synthetic"}
                backend.dtype_name = backend.vision_dtype_name = "bfloat16"
                backend.attention, backend.versions = "eager", {}
                backend.enable_thinking = backend.native_tool_protocol = True
                backend.proposer = MagicMock() if method != "ar" else None
                backend.processor, backend.target = MagicMock(), MagicMock()
                backend.processor.chat_template = "actual synthetic template"
                backend.processor.tokenizer.decode.return_value = "untouched raw continuation"
                backend.target.config.image_token_id = 99
                inputs = BatchEncoding({"input_ids": torch.tensor([[2]]), "attention_mask": torch.tensor([[1]])})
                def template(_messages, **kwargs):
                    return inputs if kwargs["tokenize"] else "synthetic native prompt" + suffix
                backend.processor.apply_chat_template.side_effect = template
                decoded = {"tokens": [10, 11], "cycles": [{"unchanged": True}], "stop_reason": "length", "timings": {}}
                with self.subTest(method=method, ar=ar_implementation, suffix=suffix), \
                        patch("torch.cuda.synchronize"), \
                        patch("sdbench.backends.gemma.prepare_messages", return_value=(messages, [])), \
                        patch("sdbench.backends.gemma.resolve_generation", return_value={"max_new_tokens": 2}), \
                        patch("sdbench.backends.gemma_decode.decode_greedy", return_value=decoded), \
                        patch.object(backend, "_native_ar", return_value=decoded), \
                        patch("sdbench.backends.gemma.make_response", side_effect=lambda *a: a):
                    result, cycles = backend.generate({"messages": messages, "generation": {}, "tools": schemas})
                    self.assertEqual(len(backend.processor.apply_chat_template.call_args_list), 2)
                    for invocation in backend.processor.apply_chat_template.call_args_list:
                        self.assertEqual(invocation.kwargs["tools"], schemas)
                        self.assertIs(invocation.kwargs["preserve_thinking"], True)
                        self.assertIs(invocation.kwargs["enable_thinking"], True)
                    comparison = result[-1]["comparison"]
                    self.assertEqual(comparison["assistant_generation_prefix"], THOUGHT_OPEN if suffix == THOUGHT_OPEN else "")
                    self.assertEqual(comparison["thinking_history_policy"], "native_structured_reasoning_preserved_v1")
                    self.assertEqual(comparison["tool_observation_policy"], "native_structured_tools_v1")
                    self.assertEqual(comparison["converted_tool_message_indices"], [])
                    self.assertEqual(result[2:4], ([10, 11], "untouched raw continuation"))
                    self.assertEqual(cycles, decoded["cycles"])

    def test_nonboolean_thinking_is_rejected_before_device_or_model_loading(self):
        from sdbench.backends.gemma import GemmaBackend
        for flag in (None, 0, 1, "false", "true", [], {}):
            with self.subTest(flag=flag), patch("torch.cuda.set_device") as device, \
                    patch("transformers.AutoProcessor.from_pretrained") as processor, \
                    patch("transformers.AutoModelForCausalLM.from_pretrained") as loader:
                with self.assertRaisesRegex(ValueError, "enable_thinking.*boolean"):
                    GemmaBackend({"method": "ar", "target_path": "local", "enable_thinking": flag})
                device.assert_not_called()
                processor.assert_not_called()
                loader.assert_not_called()

    def test_thinking_and_history_policy_match_template_and_metadata_on_all_paths(self):
        from copy import deepcopy
        import torch
        from transformers import BatchEncoding
        from sdbench.backends.gemma import GemmaBackend
        messages = [{"role": "user", "content": "Inspect."},
                    {"role": "assistant", "content": '<|channel>thought\nPrior reasoning.<channel|>{"action":"bash","command":"pwd"}'},
                    {"role": "tool", "name": "bash", "content": "/workspace"}]
        before = deepcopy(messages)
        for method, ar_implementation in (("ar", "native_generate"),
                ("ar", "explicit_cache_loop"), ("eagle3", "explicit_cache_loop"),
                ("dflash", "explicit_cache_loop")):
            for flag in (None, False, True):
                target = MagicMock()
                target.to.return_value = target
                target.eval.return_value = target
                target.config.model_type = "gemma4_unified"
                config = {"method": "ar", "target_path": "local", "target_revision": "synthetic",
                          "ar_implementation": ar_implementation}
                if flag is not None:
                    config["enable_thinking"] = flag
                with patch("torch.cuda.set_device"), \
                        patch("transformers.AutoProcessor.from_pretrained"), \
                        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=(target, COMPLETE)):
                    backend = GemmaBackend(config)
                backend.config["method"] = method
                backend.proposer = MagicMock() if method != "ar" else None
                backend.processor.chat_template = "synthetic template"
                backend.processor.tokenizer.decode.return_value = "complete raw output"
                backend.target.config.image_token_id = 99
                inputs = BatchEncoding({"input_ids": torch.tensor([[2]]), "attention_mask": torch.tensor([[1]])})
                backend.processor.apply_chat_template.return_value = inputs
                decoded = {"tokens": [10, 11, 12], "cycles": [{"untouched": True}],
                           "stop_reason": "length", "timings": {"model_seconds": 2.5}}
                with self.subTest(method=method, ar=ar_implementation, thinking=flag), \
                        patch.object(inputs, "to", return_value=inputs), \
                        patch("torch.cuda.synchronize"), \
                        patch("sdbench.backends.gemma.prepare_messages", return_value=(messages, [])), \
                        patch("sdbench.backends.gemma.resolve_generation", return_value={"max_new_tokens": 3}), \
                        patch("sdbench.backends.gemma_decode.decode_greedy", return_value=decoded) as decode, \
                        patch.object(backend, "_native_ar", return_value=decoded) as native, \
                        patch("sdbench.backends.gemma.make_response", side_effect=lambda *a: a) as response:
                    result, cycles = backend.generate({"messages": messages, "generation": {}})
                    template = backend.processor.apply_chat_template.call_args
                    self.assertIs(template.kwargs["enable_thinking"], flag is True)
                    self.assertNotIn("preserve_thinking", template.kwargs)
                    self.assertEqual(template.args[0][1]["content"], messages[1]["content"])
                    self.assertEqual(messages, before)
                    metadata = result[-1]
                    self.assertIs(metadata["comparison"]["enable_thinking"], flag is True)
                    self.assertEqual(metadata["comparison"]["thinking_history_policy"],
                                     "native_template_default_strip_content_thought_v1")
                    self.assertEqual(result[2:4], ([10, 11, 12], "complete raw output"))
                    self.assertEqual(result[-2]["model_seconds"], 2.5)
                    self.assertEqual(cycles, decoded["cycles"])
                    self.assertEqual(native.call_count, int(ar_implementation == "native_generate"))
                    self.assertEqual(decode.call_count, int(ar_implementation != "native_generate"))

    def setUp(self):
        import torch
        precision = torch.get_float32_matmul_precision()
        matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        cudnn_tf32 = torch.backends.cudnn.allow_tf32
        def restore_precision():
            torch.set_float32_matmul_precision(precision)
            torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
            torch.backends.cudnn.allow_tf32 = cudnn_tf32
        self.addCleanup(restore_precision)

    def test_target_load_uses_requested_precision_and_default_stays_bf16(self):
        import torch
        from sdbench.backends.gemma import GemmaBackend
        for dtype in (None, "bfloat16", "float16", "float32"):
            target = MagicMock()
            target.to.return_value = target
            target.eval.return_value = target
            target.config.model_type = "gemma4_unified"
            config = {"method": "ar", "target_path": "local-target"}
            if dtype is not None:
                config["dtype"] = dtype
            with self.subTest(dtype=dtype), \
                    patch("torch.cuda.set_device"), \
                    patch("transformers.AutoProcessor.from_pretrained"), \
                    patch("transformers.AutoModelForCausalLM.from_pretrained",
                          return_value=(target, COMPLETE)) as loader:
                backend = GemmaBackend(config)
                self.assertEqual(loader.call_args.kwargs["dtype"],
                                 getattr(torch, dtype or "bfloat16"))
                self.assertEqual(backend.dtype_name, dtype or "bfloat16")

    def test_unsupported_precision_is_rejected_before_loading(self):
        from sdbench.backends.gemma import GemmaBackend
        for precision in ({"dtype": "float64"},
                          {"dtype": "bfloat16", "vision_dtype": "float16"},
                          {"dtype": "float16", "vision_dtype": "float32"}):
            with self.subTest(precision=precision), \
                    patch("transformers.AutoModelForCausalLM.from_pretrained") as loader:
                with self.assertRaises(ValueError):
                    GemmaBackend({"method": "ar", "target_path": "local-target", **precision})
                loader.assert_not_called()

    def test_native_ar_rejects_invalid_logits_instead_of_generating_argmax(self):
        import torch
        from sdbench.backends.gemma import GemmaBackend
        for values in ([float("nan"), 1.0], [float("inf"), 1.0],
                       [-float("inf"), -float("inf")]):
            backend = GemmaBackend.__new__(GemmaBackend)
            backend.torch = torch
            backend.config = {}
            backend.target = MagicMock()

            def generate(**kwargs):
                logits = torch.tensor([values])
                for processor in kwargs.get("logits_processor", []):
                    logits = processor(kwargs["input_ids"], logits)
                return torch.cat((kwargs["input_ids"], logits.argmax(-1, keepdim=True)), dim=1)

            backend.target.generate.side_effect = generate
            with self.subTest(values=values), patch("torch.cuda.synchronize"):
                with self.assertRaisesRegex(ValueError, "target logits"):
                    backend._native_ar({"input_ids": torch.tensor([[3]])},
                                       {"max_new_tokens": 1, "eos_token_ids": [],
                                        "suppress_tokens": []})

    def test_native_logits_validation_preserves_finite_scores_and_suppression(self):
        import torch
        from sdbench.backends.gemma_decode import FiniteLogitsProcessor, _target_tokens
        scores = torch.tensor([[1.0, -torch.inf, 2.0]])
        result = FiniteLogitsProcessor()(torch.tensor([[3]]), scores)
        self.assertIs(result, scores)
        self.assertEqual(_target_tokens(scores, []).tolist(), [2])
        self.assertEqual(_target_tokens(scores, [2]).tolist(), [0])

    def test_mixed_vision_precision_preserves_bf16_projector_weights(self):
        import torch
        from sdbench.backends.gemma import GemmaBackend
        target = MagicMock()
        target.to.return_value = target
        target.eval.return_value = target
        target.config.model_type = "gemma4_unified"
        with patch("torch.cuda.set_device"), \
                patch("transformers.AutoProcessor.from_pretrained"), \
                patch("transformers.AutoModelForCausalLM.from_pretrained",
                      return_value=(target, COMPLETE)) as loader:
            backend = GemmaBackend({"method": "ar", "target_path": "local",
                                    "dtype": "float16", "vision_dtype": "bfloat16"})
        # Loading original BF16 avoids losing vision weight information through
        # an FP16 round-trip. Only text layers and output head are then cast.
        self.assertEqual(loader.call_args.kwargs["dtype"], torch.bfloat16)
        target.model.language_model.to.assert_called_once_with(dtype=torch.float16)
        target.lm_head.to.assert_called_once_with(dtype=torch.float16)
        target.model.embed_vision.to.assert_not_called()
        self.assertEqual(backend.vision_dtype_name, "bfloat16")

    def test_draft_and_target_receive_same_explicit_precision(self):
        import torch
        from pathlib import Path
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/DeepSpec"))
        from deepspec.eval.eagle3.evaluator import Gemma4Eagle3Evaluator
        from deepspec.eval.dspark.evaluator import Gemma4DSparkEvaluator
        from sdbench.backends.gemma import GemmaBackend
        for method, cls, dtype in ((method, cls, dtype)
                for method, cls in (("eagle3", Gemma4Eagle3Evaluator), ("dflash", Gemma4DSparkEvaluator))
                for dtype in ("float16", "float32")):
            target, draft = MagicMock(), MagicMock()
            for model in (target, draft):
                model.to.return_value = model
                model.eval.return_value = model
            target.config.model_type = "gemma4_unified"
            draft.config.draft_num_hidden_layers = 1
            draft.config.markov_rank = 0
            draft.confidence_head = None
            def load_target(*args, **kwargs):
                self.assertEqual(torch.empty(0).device.type, "cpu")
                return target, COMPLETE
            def load_draft(*args, **kwargs):
                self.assertEqual(torch.empty(0).device.type, "cpu")
                return draft, COMPLETE
            with self.subTest(method=method, dtype=dtype), \
                    torch.device("meta"), \
                    patch("torch.cuda.set_device"), \
                    patch("transformers.AutoProcessor.from_pretrained"), \
                    patch("deepspec.eval.base_evaluator.assert_no_final_target_layer"), \
                    patch("transformers.AutoModelForCausalLM.from_pretrained",
                          side_effect=load_target) as target_loader, \
                    patch.object(cls.draft_model_cls, "from_pretrained",
                                 side_effect=load_draft) as draft_loader:
                backend = GemmaBackend({"method": method, "target_path": "target",
                                        "draft_path": "draft", "dtype": dtype})
                self.assertEqual(target_loader.call_args.kwargs["dtype"], getattr(torch, dtype))
                self.assertEqual(draft_loader.call_args.kwargs["dtype"], getattr(torch, dtype))
                self.assertIs(backend.proposer.draft_model, draft)

    def test_mixed_fp32_casts_text_on_cpu_and_keeps_original_vision(self):
        import torch
        from types import SimpleNamespace
        from sdbench.backends.gemma import GemmaBackend
        test = self
        class TinyTarget(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.language_model = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
                self.model.embed_vision = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
                self.lm_head = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
                self.config = SimpleNamespace(model_type="gemma4_unified")
                self.vision_before = self.model.embed_vision.weight.detach().clone()
            def to(self, device):
                test.assertEqual(torch.device(device).type, "cuda")
                for part in (self.model.language_model, self.lm_head):
                    test.assertEqual(part.weight.dtype, torch.float32)
                    test.assertEqual(part.weight.device.type, "cpu")
                test.assertEqual(self.model.embed_vision.weight.dtype, torch.bfloat16)
                test.assertTrue(torch.equal(self.vision_before, self.model.embed_vision.weight))
                return self  # Inspect the transfer boundary without using a GPU.
        target = TinyTarget()
        def load(*args, **kwargs):
            self.assertEqual(torch.get_default_device().type, "cpu")
            self.assertEqual(kwargs["dtype"], torch.bfloat16)
            return target, COMPLETE
        with patch("torch.cuda.set_device"), \
                patch("transformers.AutoProcessor.from_pretrained"), \
                patch("transformers.AutoModelForCausalLM.from_pretrained", side_effect=load):
            backend = GemmaBackend({"method": "ar", "target_path": "local",
                                    "dtype": "float32", "vision_dtype": "bfloat16"})
        self.assertIs(backend.target, target)

    def test_fp32_policy_is_ieee_and_metadata_records_actual_flags_on_all_paths(self):
        import torch
        from sdbench.backends.gemma import GemmaBackend
        from transformers import BatchEncoding
        for method, ar_implementation in (("ar", "native_generate"),
                ("ar", "explicit_cache_loop"), ("eagle3", "explicit_cache_loop"),
                ("dflash", "explicit_cache_loop")):
            target = MagicMock()
            target.to.return_value = target
            target.eval.return_value = target
            target.config.model_type = "gemma4_unified"
            torch.set_float32_matmul_precision("medium")
            torch.backends.cudnn.allow_tf32 = True
            with patch("torch.cuda.set_device"), \
                    patch("transformers.AutoProcessor.from_pretrained"), \
                    patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=(target, COMPLETE)):
                backend = GemmaBackend({"method": "ar", "target_path": "local", "dtype": "float32",
                                        "target_revision": "synthetic", "ar_implementation": ar_implementation})
            self.assertEqual(torch.get_float32_matmul_precision(), "highest")
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            backend.config["method"] = method
            backend.proposer = MagicMock() if method != "ar" else None
            backend.processor.chat_template = "synthetic template"
            backend.target.config.image_token_id = 99
            inputs = BatchEncoding({"input_ids": torch.tensor([[2]]), "attention_mask": torch.tensor([[1]])})
            backend.processor.apply_chat_template.return_value = inputs
            decoded = {"tokens": [], "cycles": [], "stop_reason": "length", "timings": {}}
            # Change actual state after initialization: metadata must report execution state.
            torch.backends.cudnn.allow_tf32 = True
            with self.subTest(method=method, ar_implementation=ar_implementation), \
                    patch.object(inputs, "to", return_value=inputs), \
                    patch("torch.cuda.synchronize"), \
                    patch("sdbench.backends.gemma.prepare_messages", return_value=([], [])), \
                    patch("sdbench.backends.gemma.resolve_generation", return_value={"max_new_tokens": 0}), \
                    patch("sdbench.backends.gemma_decode.decode_greedy", return_value=decoded), \
                    patch.object(backend, "_native_ar", return_value=decoded), \
                    patch("sdbench.backends.gemma.make_response", side_effect=lambda *a: a[-1]):
                metadata, _ = backend.generate({"messages": [], "generation": {}})
                comparison = metadata["comparison"]
                self.assertEqual(comparison["float32_matmul_precision"], "highest")
                self.assertIs(comparison["allow_tf32_matmul"], False)
                self.assertIs(comparison["allow_tf32_cudnn"], True)


if __name__ == "__main__":
    unittest.main()
