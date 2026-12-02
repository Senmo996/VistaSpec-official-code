"""Gemma 4 Unified target with DeepSpec EAGLE-3 or DFlash draft models."""
from __future__ import annotations

from copy import copy, deepcopy
from contextlib import nullcontext
import gc
import hashlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from sdbench.runtime import (BackendFailure, json_digest, make_response, prepare_messages,
                             require_complete_weights, resolve_generation)


def _validate_native_history(messages):
    """The native template scans tool messages; reject associations it would lose."""
    from sdbench.agent import NATIVE_TOOL_ARGUMENTS
    pending, seen = None, set()
    for message in messages:
        if message.get("tool_responses"):
            raise ValueError("native history requires associated role:tool observations")
        if message["role"] == "tool":
            if pending is None:
                raise ValueError("native history contains an orphan or duplicate tool observation")
            call_id, name = pending
            if message.get("tool_call_id") != call_id or message.get("name", name) != name:
                raise ValueError("native tool observation does not match its call ID and name")
            pending = None
            continue
        if pending is not None:
            raise ValueError("native tool call requires an immediately associated observation")
        calls = message.get("tool_calls")
        if not calls:
            continue
        if message["role"] != "assistant" or not isinstance(calls, list) or len(calls) != 1:
            raise ValueError("native assistant requires exactly one structured tool call")
        call = calls[0]
        if not isinstance(call, dict) or call.get("type") != "function":
            raise ValueError("native tool call requires a function object")
        call_id, function = call.get("id"), call.get("function")
        if not isinstance(call_id, str) or not call_id.strip() or call_id in seen:
            raise ValueError("native tool call requires a unique nonempty ID")
        if not isinstance(function, dict):
            raise ValueError("native tool call requires a function object")
        name = function.get("name")
        key = NATIVE_TOOL_ARGUMENTS.get(name) if isinstance(name, str) else None
        arguments = function.get("arguments")
        if (key is None or not isinstance(arguments, dict) or set(arguments) != {key}
                or not isinstance(arguments[key], str)):
            raise ValueError("native tool call requires a supported name and one string argument")
        if not isinstance(message.get("reasoning", ""), str):
            raise ValueError("native assistant reasoning must be a string")
        seen.add(call_id)
        pending = call_id, name
    if pending is not None:
        raise ValueError("native tool call is missing its associated observation")


def render_tool_observations(messages, *, native_tool_protocol=False):
    """Keep native structured calls; render otherwise ignored tool observations."""
    if type(native_tool_protocol) is not bool:
        raise ValueError("native_tool_protocol must be a boolean")
    if native_tool_protocol:
        _validate_native_history(messages)
    result = deepcopy(messages)
    structured = False
    assistant_images = False
    converted = []
    for index, message in enumerate(result):
        if message["role"] != "tool":
            calls = message.get("tool_calls", [])
            for call in calls:
                arguments = call["function"].get("arguments")
                if arguments is not None and not isinstance(arguments, dict):
                    raise ValueError("Gemma tool call arguments must be a JSON object")
            structured = message["role"] == "assistant" and bool(calls)
            assistant_images = structured and isinstance(message["content"], list) and any(
                block["type"] in {"image", "image_url"} for block in message["content"])
        elif structured and assistant_images and isinstance(message["content"], list) and any(
                block["type"] in {"image", "image_url"} for block in message["content"]):
            raise ValueError("Gemma template image ordering is ambiguous for assistant/tool images")
        elif not structured:
            content = message["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            message["role"] = "user"
            message["content"] = [
                {"type": "text", "text": f"Tool observation ({message.get('name', 'tool')}):\n"},
                *content,
            ]
            converted.append(index)
    return result, converted


class GemmaBackend:
    def __init__(self, config):
        options = {
            'cache_implementation': ('full_dynamic', 'sliding_rollback'),
            'target_feature_mode': ('all', 'selected'),
            'timing_detail': ('cycle', 'aggregate'),
            'sdpa_backend': ('default', 'efficient'),
        }
        for key, allowed in options.items():
            if config.get(key, allowed[0]) not in allowed:
                raise ValueError(f'Gemma {key} must be one of {allowed}')
        if config.get('sdpa_backend') == 'efficient' and config.get('attention') != 'sdpa':
            raise ValueError('efficient sdpa_backend requires attention=sdpa')
        self.enable_thinking = config.get("enable_thinking", False)
        if type(self.enable_thinking) is not bool:
            raise ValueError("Gemma enable_thinking must be a boolean")
        self.native_tool_protocol = config.get("native_tool_protocol", False)
        if type(self.native_tool_protocol) is not bool:
            raise ValueError("Gemma native_tool_protocol must be a boolean")
        if self.native_tool_protocol and not self.enable_thinking:
            raise ValueError("Gemma native_tool_protocol requires enable_thinking")
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.config = deepcopy(config)
        self.torch = torch
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__}
        if config["method"] not in {"ar", "eagle3", "dflash"}:
            raise ValueError("Gemma supports ar/eagle3/dflash")
        self.dtype_name = config.get("dtype", "bfloat16")
        if self.dtype_name not in {"bfloat16", "float16", "float32"}:
            raise ValueError("Gemma dtype must be bfloat16, float16 or explicit float32")
        self.vision_dtype_name = config.get("vision_dtype", self.dtype_name)
        if self.vision_dtype_name not in {self.dtype_name, "bfloat16"}:
            raise ValueError("Gemma vision dtype must match text dtype or preserve bfloat16")
        dtype = getattr(torch, self.dtype_name)
        mixed_vision = self.vision_dtype_name != self.dtype_name
        self.device = torch.device(config.get("device", "cuda:0"))
        if self.device.type != "cuda":
            raise ValueError("real Gemma backend requires an explicitly selected CUDA device")
        if self.dtype_name == "float32":
            # This is an explicit correctness mode shared by native/custom AR
            # and both draft paths. Do not allow reduced-precision FP32 GEMMs.
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_device(self.device)
        self.attention = config.get("attention", "eager")
        self.processor = AutoProcessor.from_pretrained(config["target_path"], local_files_only=True)
        if self.native_tool_protocol:
            from sdbench.gemma_agent import tool_images_inside_response_template
            self.source_chat_template_sha256 = json_digest(self.processor.chat_template)
            self.processor.chat_template = tool_images_inside_response_template(self.processor.chat_template)
        with torch.device("cpu"):
            target, loading_info = AutoModelForCausalLM.from_pretrained(
                config["target_path"], dtype=torch.bfloat16 if mixed_vision else dtype,
                attn_implementation=self.attention, local_files_only=True, output_loading_info=True)
        require_complete_weights(loading_info, "Gemma target")
        if target.config.model_type != "gemma4_unified":
            raise ValueError("expected Gemma 4 Unified target")
        if mixed_vision:
            # The vision patch projection can exceed FP16 range. Preserve its
            # original BF16 weights. Cast text on CPU before the CUDA transfer
            # so FP32 conversion does not overlap BF16/FP32 copies on the GPU.
            target.model.language_model.to(dtype=dtype)
            target.lm_head.to(dtype=dtype)
        self.placement = None
        if config.get('target_split_layer') is not None:
            if str(self.device) != 'cuda:0' or config.get('ar_implementation') == 'native_generate':
                raise ValueError('Split placement requires cuda:0 and the explicit cache loop')
            from .gemma_placement import TwoDevicePlacement
            self.placement = TwoDevicePlacement(target, config['target_split_layer'])
            self.target = target
        else:
            self.target = target.to(self.device).eval()
        self._loaded_drafts = {}  # draft weights by path; shared with siblings (shallow copies)
        self.proposer = self._load_proposer(config, dtype) if config["method"] != "ar" else None

    def _load_proposer(self, config, dtype):
        """Upstream DeepSpec EAGLE-3 or DFlash proposer on this backend's target and device."""
        torch = self.torch
        root = Path(__file__).resolve().parents[2]
        source = Path(config.get("source_path", root / "third_party/DeepSpec")).resolve()
        sys.path.insert(0, str(source))
        from deepspec.eval.base_evaluator import assert_no_final_target_layer
        if config["method"] == "eagle3":
            from deepspec.eval.eagle3.evaluator import Gemma4Eagle3Evaluator
            cls = Gemma4Eagle3Evaluator
        else:
            from deepspec.eval.dspark.evaluator import Gemma4DSparkEvaluator
            cls = Gemma4DSparkEvaluator
        if config.get("draft_turn_crop"):
            # ReTurn C1 + C2 (gemma_return.py); always with position compaction, the only rule ReTurn uses.
            policy = config.get("draft_turn_policy")
            if not config.get("draft_position_compaction") or not isinstance(policy, dict) \
                    or set(policy) != {"observations", "replies"}:
                raise ValueError("draft_turn_crop needs draft_position_compaction and draft_turn_policy")
            from .gemma_return import make_c3_dflash, make_c3_eagle3, make_return_dflash, make_return_eagle3
            if config.get("draft_rectifier"):  # C3 (gemma_return.py): rectified generated-row features
                cls = (make_c3_eagle3 if config["method"] == "eagle3" else make_c3_dflash)(cls)
            else:
                cls = (make_return_eagle3 if config["method"] == "eagle3" else make_return_dflash)(cls)
        elif (config.get("draft_position_compaction") or config.get("draft_turn_policy")
              or config.get("draft_rectifier")):
            raise ValueError("draft_position_compaction / draft_turn_policy / draft_rectifier only apply with "
                             "draft_turn_crop")
        # Siblings using the same draft (e.g. original and ReTurn) share one copy of its weights; per-request
        # draft state lives in the proposer's context, not in the model.
        key = (config["draft_path"], config.get("draft_revision"), bool(config.get("share_draft_vocab")))
        loaded = getattr(self, "_loaded_drafts", None)
        if loaded is not None and key in loaded:
            draft = loaded[key]
        else:
            draft = self._load_draft(cls, config, dtype)
            if loaded is not None:
                loaded[key] = draft
        assert_no_final_target_layer(self.target, draft.target_layer_ids)
        proposer = self._finish_proposer(cls, config, draft)
        if config.get("draft_rectifier"):
            from .gemma_return import GemmaHiddenAttentionMass, load_rectifier
            net, saved = load_rectifier(torch, config["draft_rectifier"], self.device)
            if saved["method"] != config["method"]:
                raise ValueError(f"rectifier was trained for {saved['method']}, not {config['method']}")
            if loaded is None:
                raise ValueError("draft_rectifier needs the shared draft registry")
            if "signal_mass" not in loaded:  # one sdpa wrapper per process, shared by siblings (no-op unless armed)
                loaded["signal_mass"] = GemmaHiddenAttentionMass(torch).install()
            proposer.rectifier, proposer.signal_layers = net, list(saved["signal_layers"])
            proposer.mass = loaded["signal_mass"]
        return proposer

    def _load_draft(self, cls, config, dtype):
        torch = self.torch
        with torch.device("cpu"):
            draft, loading_info = cls.draft_model_cls.from_pretrained(
                config["draft_path"], dtype=dtype,
                attn_implementation="sdpa", local_files_only=True, output_loading_info=True)
        require_complete_weights(loading_info, "Gemma draft")
        if config.get("share_draft_vocab"):
            # The released drafts store byte-identical copies of the target's tied
            # embedding as embed_tokens and lm_head; reuse the target tensor (saves 4 GB per draft).
            shared = self.target.get_input_embeddings().weight
            reference = shared.detach().cpu()
            for module in (draft.embed_tokens, draft.lm_head):
                if not torch.equal(module.weight, reference):
                    raise ValueError("draft vocab weights differ from the target embedding; cannot share")
                module.weight = shared
            del reference
        return draft.to(self.device).eval()

    def _finish_proposer(self, cls, config, draft):
        if config["method"] == "eagle3" and draft.config.draft_num_hidden_layers != 1:
            raise ValueError("upstream EAGLE cache update requires exactly one draft layer")
        if config["method"] == "dflash":
            if getattr(draft.config, "markov_rank", 0) != 0 or draft.confidence_head is not None:
                raise ValueError("DFlash requires the rank-zero checkpoint without confidence head")
        # Only bypass distributed evaluation/bootstrap. Proposal and cache update
        # remain the exact upstream implementations, with their actual weights.
        proposer = cls.__new__(cls)
        proposer.args = SimpleNamespace(temperature=0.0, confidence_threshold=0.0)
        proposer.target_model, proposer.draft_model = self.target, draft
        proposer.is_block = config["method"] == "dflash"
        return proposer

    def sibling(self, config):
        """Another method on the same loaded target (same weights, processor and device): AR, EAGLE-3 or DFlash.
        Method/draft options may differ; the target placement is shared, including a two-GPU target."""
        changed = {k for k in set(config) | set(self.config) if config.get(k) != self.config.get(k)}
        if not changed <= {"method", "draft_path", "draft_revision", "draft_turn_crop", "draft_turn_policy",
                           "draft_position_compaction", "draft_rectifier"}:
            raise ValueError(f"sibling may only change the method and draft: {sorted(changed)}")
        if config["method"] not in {"ar", "eagle3", "dflash"}:
            raise ValueError("sibling supports ar/eagle3/dflash")
        other = copy(self)
        other.config = deepcopy(config)
        other.proposer = (None if config["method"] == "ar"
                          else self._load_proposer(config, getattr(self.torch, self.dtype_name)))
        return other

    def release_idle_resources(self):
        """Return unused allocator memory after a request has fully unwound."""
        gc.collect()
        devices = (self.placement.primary, self.placement.secondary) if getattr(self, 'placement', None) else (self.device,)
        for device in devices:
            with self.torch.cuda.device(device):
                self.torch.cuda.empty_cache()

    def _attention_context(self):
        if self.config.get('sdpa_backend', 'default') == 'efficient':
            from torch.nn.attention import sdpa_kernel, SDPBackend
            return sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
        return nullcontext()

    def _new_cache(self):
        if self.config.get('cache_implementation', 'full_dynamic') == 'sliding_rollback':
            from .gemma_memory import make_rollback_cache
            return make_rollback_cache(self.target.config, rollback_tokens=7)
        from transformers import DynamicCache
        return DynamicCache()

    def _decode_target(self, **kwargs):
        placement = getattr(self, 'placement', None)
        with self._attention_context(), (placement.forward_scope() if placement else nullcontext()):
            if (kwargs.get('output_hidden_states') and self.proposer is not None
                    and self.config.get('target_feature_mode', 'all') == 'selected'):
                from .gemma_memory import SelectedHiddenStates
                with SelectedHiddenStates(self.target.model.language_model,
                        self.proposer.draft_model.target_layer_ids) as capture:
                    output = self.target(**{**kwargs, 'output_hidden_states': False})
                    output.hidden_states = capture.result()
                    if placement:
                        output.hidden_states = placement.gather_hidden(output.hidden_states)
                    return output
            output = self.target(**kwargs)
            if placement and kwargs.get('output_hidden_states'):
                output.hidden_states = placement.gather_hidden(output.hidden_states)
            return output

    def _native_ar(self, inputs, generation):
        from .gemma_decode import FiniteLogitsProcessor
        if generation.get("repetition_stop"):
            raise ValueError("native_generate does not implement generation.repetition_stop")
        torch = self.torch
        budget = generation["max_new_tokens"]
        torch.cuda.synchronize()
        started = time.perf_counter()
        if budget:
            with torch.inference_mode(), self._attention_context():
                output = self.target.generate(
                    **inputs, past_key_values=self._new_cache(), max_new_tokens=budget,
                    do_sample=False, temperature=None, top_p=None, top_k=None,
                    repetition_penalty=generation.get("repetition_penalty", 1.0),
                    eos_token_id=generation["eos_token_ids"],
                    suppress_tokens=generation["suppress_tokens"] or None,
                    logits_processor=[FiniteLogitsProcessor()],
                )
            tokens = output[0, inputs["input_ids"].shape[1]:].tolist()
        else:
            tokens = []
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        cycles = [{
            "cycle_index": index, "proposal_count": 0, "proposed_token_ids": [],
            "accepted_token_ids": [], "root_token_id": token, "committed_token_ids": [token],
        } for index, token in enumerate(tokens)]
        return {"tokens": tokens, "cycles": cycles,
                "stop_reason": "eos" if tokens and tokens[-1] in generation["eos_token_ids"] else "length",
                "timings": {"prefill_seconds": None, "decode_seconds": None, "model_seconds": elapsed}}

    def generate(self, request):
        from .gemma_decode import decode_greedy, capture_partial_timings
        torch = self.torch
        total_started = time.perf_counter()
        native_options = {}
        if self.native_tool_protocol:
            from sdbench.gemma_agent import validate_tool_schemas
            native_options = {"tools": validate_tool_schemas(request.get("tools")),
                              "preserve_thinking": True}
        messages, images = prepare_messages(request["messages"])
        messages, converted = render_tool_observations(messages, native_tool_protocol=self.native_tool_protocol)
        if self.native_tool_protocol:
            from sdbench.agent import THOUGHT_OPEN
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=self.enable_thinking, **native_options)
            if isinstance(prompt, str) and prompt.endswith(THOUGHT_OPEN):
                generation_prefix = THOUGHT_OPEN
            elif isinstance(prompt, str) and prompt.endswith("<|turn>model\n"):
                generation_prefix = ""
            else:
                raise ValueError("native template has an unsupported assistant generation prefix")
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=self.enable_thinking,
            processor_kwargs={"padding": False, "truncation": False, "return_mm_token_type_ids": True},
            **native_options,
        )
        processed_images = {
            key: {"shape": list(inputs[key].shape), "dtype": str(inputs[key].dtype),
                  "sha256": hashlib.sha256(inputs[key].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}
            for key in ("pixel_values", "image_position_ids", "mm_token_type_ids") if key in inputs
        }
        inputs = inputs.to(self.device)
        length = inputs["input_ids"].shape[1]
        generation = resolve_generation(request["generation"], self.target.generation_config)
        if length + generation["max_new_tokens"] > self.config.get("max_context_tokens", 4096):
            raise ValueError("request exceeds configured context budget; history was not truncated")
        if not bool(inputs["attention_mask"].all()):
            raise ValueError("initial Gemma protocol requires unpadded batch-one input")
        if images and not {"pixel_values", "image_position_ids", "mm_token_type_ids"}.issubset(inputs):
            raise ValueError("processor did not preserve required multimodal inputs")
        input_ids = inputs["input_ids"].tolist()
        comparison = {
            "target_revision": self.config["target_revision"], "dtype": self.dtype_name,
            "vision_dtype": self.vision_dtype_name,
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "attention": self.attention, "resolved_generation": generation,
            "sdpa_backend": self.config.get('sdpa_backend', 'default'),
            "cache_implementation": self.config.get('cache_implementation', 'full_dynamic'),
            "input_token_ids_sha256": json_digest(input_ids),
            "chat_template_sha256": json_digest(self.processor.chat_template),
            "images": images, "processed_image_tensors": processed_images,
            "enable_thinking": self.enable_thinking,
            # Store full request history; the native template's default strips
            # thought content while rendering the next input on every path.
            "thinking_history_policy": "native_template_default_strip_content_thought_v1",
            "tool_observation_policy": "unstructured_tool_as_user_v1",
            "converted_tool_message_indices": converted,
        }
        if self.native_tool_protocol:
            comparison.update(native_tool_protocol=True,
                assistant_generation_prefix=generation_prefix,
                thinking_history_policy="native_structured_reasoning_preserved_v1",
                tool_observation_policy="native_structured_tools_v1")
            if hasattr(self, "source_chat_template_sha256"):
                comparison.update(source_chat_template_sha256=self.source_chat_template_sha256,
                    tool_image_boundary_policy="inside_tool_response_v1")
        if getattr(self, 'placement', None):
            comparison['target_placement'] = self.placement.metadata
        if self.proposer is not None and self.config.get("draft_turn_crop"):
            from .gemma_return import gemma_turn_keep
            keep = gemma_turn_keep(input_ids[0], **self.config["draft_turn_policy"])
            comparison["draft_context"] = dict(self.proposer.set_keep(keep, torch, self.device, ids=input_ids[0]),
                                               policy=self.config["draft_turn_policy"], position_compaction=True)
        # Resolve processor/transfer work before timing model execution.
        torch.cuda.synchronize()
        preprocess_seconds = time.perf_counter() - total_started
        if self.config.get("ar_implementation") == "native_generate":
            if self.config["method"] != "ar":
                raise ValueError("native_generate is an AR reference only")
            decoded = self._native_ar(inputs, generation)
        else:
            progress = {"tokens": [], "cycles": []}
            try:
                decoded = decode_greedy(self._decode_target, inputs, generation,
                                        proposer=self.proposer, progress=progress,
                                        cache_factory=self._new_cache,
                                        detailed_timing=self.config.get('timing_detail', 'cycle') == 'cycle')
            except Exception as error:
                partial_timings = capture_partial_timings(progress)
                partial = {
                    "output_token_ids": progress["tokens"],
                    "output_text": self.processor.tokenizer.decode(progress["tokens"], skip_special_tokens=False),
                    "metadata": {"comparison": comparison, "versions": self.versions,
                                 "partial_output": True, "timing_error": progress.get("timing_error")},
                    "timings": {**partial_timings, "preprocess_seconds": preprocess_seconds,
                                "total_seconds": time.perf_counter() - total_started},
                }
                raise BackendFailure(error, partial, progress["cycles"]) from error
        tokens, cycles = decoded["tokens"], decoded["cycles"]
        text = self.processor.tokenizer.decode(tokens, skip_special_tokens=False)
        timings = {**decoded["timings"], "preprocess_seconds": preprocess_seconds,
                   "total_seconds": time.perf_counter() - total_started}
        metadata = {
            "comparison": comparison, "versions": self.versions,
            "input_token_count": length, "image_count": len(images),
            "visual_token_count": int((inputs["input_ids"] == self.target.config.image_token_id).sum().item()),
            "draft_revision": self.config.get("draft_revision"),
            "draft_attention": "sdpa" if self.proposer else None,
            "max_proposal_tokens": self.proposer.max_proposal_tokens if self.proposer else 0,
            "timing_mode": ("synchronized_wall_clock_with_token_trace"
                            if self.config.get("ar_implementation") == "native_generate"
                            else ('cuda_events_aggregate_with_token_trace'
                                  if self.config.get('timing_detail') == 'aggregate'
                                  else "cuda_events_with_detailed_trace")),
            "target_feature_mode": self.config.get('target_feature_mode', 'all'),
            "ar_implementation": self.config.get("ar_implementation", "explicit_cache_loop"),
            "history_policy": "full_request_prefill",
            "cache_policy": ('sliding_window_with_7_token_rollback'
                             if self.config.get('cache_implementation') == 'sliding_rollback'
                             else "full_dynamic_cache_with_sliding_masks"),
        }
        response = make_response(self.config, request, tokens, text, decoded["stop_reason"],
                                 cycles, timings, metadata)
        return response, cycles
