"""Real Qwen2.5-VL native AR, ViSpec and HiViS decoding adapters.

Framework imports are lazy so CPU protocol tooling can import trace helpers.
Each generate() call rebuilds the complete multimodal history and target/draft
caches. There is no algorithm fallback.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import sys
import time

from ..contracts import validate_cycle
from ..runtime import BackendFailure, json_digest, make_response, prepare_messages, resolve_generation, stop_prefix


def tree_cycle(index, tree_tokens, retrieve_indices, *, best, accepted,
               next_token, remaining, eos):
    """Convert actual evaluated tree evidence into the shared prefix protocol."""
    indices = retrieve_indices[best]
    valid = [i for i in indices if i >= 0]
    if not valid or valid[0] != 0:
        raise ValueError("selected tree path must begin with target-selected root")
    proposed = [int(tree_tokens[i]) for i in valid[1:]]
    if not 0 <= accepted <= len(proposed):
        raise ValueError("accepted count exceeds valid selected tree path")
    root = int(tree_tokens[0])
    accepted_tokens = proposed[:accepted]
    committed, reason = stop_prefix([root] + accepted_tokens, remaining, eos)
    cycle = {
        "cycle_index": index, "proposal_kind": "tree",
        "proposed_token_ids": proposed, "accepted_token_ids": accepted_tokens,
        "root_token_id": root, "committed_token_ids": committed,
        "proposal_count": len(tree_tokens) - 1,
        "tree_token_ids": list(tree_tokens), "retrieve_indices": retrieve_indices,
        "draft_seconds": None, "verify_seconds": None, "total_seconds": None,
    }
    extra_key = "bonus_token_id" if proposed and accepted == len(proposed) else "correction_token_id"
    cycle[extra_key] = int(next_token)
    return validate_cycle(cycle), reason


def compact_cache(storage_list, lengths, *, previous_length, tree_indices):
    """Copy accepted tree nodes to a contiguous prefix using upstream KV layout."""
    selected = tree_indices + previous_length
    count = tree_indices.numel()
    for storage in storage_list:
        source = storage.index_select(-2, selected.to(storage.device))
        storage[..., previous_length:previous_length + count, :].copy_(source)
    lengths.fill_(previous_length + count)


def continuation_positions(tree_positions, prefix_length, rope_delta):
    """Qwen continuation positions are three-axis mRoPE, including visual delta."""
    return (tree_positions[None] + prefix_length + rope_delta).unsqueeze(0).expand(3, -1, -1)


def tensor_provenance(tensor):
    """Hash concrete CPU processor output, including dtype and shape."""
    import torch
    contiguous = tensor.detach().cpu().contiguous()
    return {"shape": list(contiguous.shape), "dtype": str(contiguous.dtype),
            "sha256": hashlib.sha256(contiguous.view(torch.uint8).numpy().tobytes()).hexdigest()}


def load_target_strict(model_class, path, **kwargs):
    """Use native TF conversion/tied-key handling, reject all remaining failures."""
    kwargs["output_loading_info"] = True
    model, info = model_class.from_pretrained(path, **kwargs)
    failures = {key: info[key] for key in
                ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
                if info.get(key)}
    if failures:
        raise RuntimeError(f"target checkpoint failed strict loading: {failures}")
    return model


class QwenBackend:
    """One process, one target and optional original upstream draft model."""

    def __init__(self, config):
        self.config = dict(config)
        backend, method = config["backend"], config["method"]
        supported = {"qwen-native": {"ar"}, "qwen-vispec": {"ar", "vispec"},
                     "qwen-hivis": {"ar", "hivis"}}
        if backend not in supported or method not in supported[backend]:
            raise ValueError(f"unsupported Qwen backend/method: {backend}/{method}")
        if (config.get("dtype", "bfloat16") not in {"bfloat16", "float32"}
                or config.get("attention", "eager") != "eager"):
            raise ValueError("Qwen adapters require bfloat16 or float32 and eager attention")
        self.config.setdefault("dtype", "bfloat16")
        self.config.setdefault("attention", "eager")
        self.config.setdefault("max_context_tokens", 4096)
        self.config.setdefault("max_pixels", 262144)
        self.config.setdefault("min_pixels", 3136)
        if not 1 <= self.config["max_context_tokens"] <= 8192:
            raise ValueError("Qwen adapters currently support max_context_tokens in [1, 8192]")
        self.family = backend.removeprefix("qwen-")
        self.total_token = config.get("total_token", 30 if self.family == "vispec" else 59)
        self.depth = config.get("depth", 3 if self.family == "vispec" else 5)
        self.top_k = config.get("top_k", 8 if self.family == "vispec" else 10)
        if self.family != "native":
            if (any(type(value) is not int for value in (self.total_token, self.depth, self.top_k))
                    or self.total_token < 2 or self.depth < 0 or self.top_k < 1):
                raise ValueError("invalid tree size, depth or top_k")
            if self.total_token - 1 > self.top_k + self.depth * self.top_k ** 2:
                raise ValueError("total_token exceeds tree candidate capacity")
        import torch
        import transformers
        from transformers import AutoProcessor, GenerationConfig, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        # FP32 is an explicit correctness-diagnostic mode. Keep IEEE precision
        # across native/custom targets; never change dtype after a mismatch.
        if self.config["dtype"] == "float32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device(config.get("device", "cuda:0"))
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Qwen inference requires one explicit CUDA device, e.g. cuda:0")
        target = str(Path(config["target_path"]).resolve())
        if not Path(target).is_dir():
            raise ValueError(f"target_path is not a local model directory: {target}")
        self.processor = AutoProcessor.from_pretrained(
            target, local_files_only=True, use_fast=False, min_pixels=self.config["min_pixels"],
            max_pixels=self.config["max_pixels"])
        self.generation_config = GenerationConfig.from_pretrained(target, local_files_only=True)
        load = dict(torch_dtype=getattr(torch, self.config["dtype"]),
                    device_map={"": str(self.device)},
                    attn_implementation="eager", local_files_only=True)
        if self.family == "native":
            self.model = load_target_strict(Qwen2_5_VLForConditionalGeneration, target, **load).eval()
            self.target = self.model
        else:
            draft = str(Path(config["draft_path"]).resolve())
            if not Path(draft, "config.json").is_file():
                raise ValueError("draft_path must contain the original draft config and checkpoint")
            repo = Path(__file__).resolve().parents[2] / "third_party" / (
                "ViSpec" if self.family == "vispec" else "HiViS")
            sys.path.insert(0, str(repo))
            if self.family == "vispec":
                from vispec.model.spec_model_ours import SpecModel
                self.model = SpecModel.from_pretrained(
                    base_model_path=target, spec_model_path=draft,
                    total_token=self.total_token, depth=self.depth, top_k=self.top_k,
                    num_q=int(config.get("num_q", 2)), **load).eval()
                self.target = self.model.base_model
                self.target_decoder = self.target.model
                self.draft = self.model.spec_layer
                self.head = self.target.lm_head
                self.rope_owner = self.target
                self.utils = importlib.import_module("vispec.model.utils")
                self.KVCache = importlib.import_module("vispec.model.kv_cache").KVCache
            else:
                from hivis.model.model_hivis import EaModel
                self.model = EaModel.from_pretrained(
                    base_model_path=target, ea_model_path=draft, draft_method="hivis",
                    total_token=self.total_token, depth=self.depth, top_k=self.top_k,
                    **load).eval()
                self.target = self.model.embed_model
                self.target_decoder = self.model.base_model
                self.draft = self.model.ea_layer
                self.head = self.target.lm_head
                self.rope_owner = self.target.model
                self.utils = importlib.import_module("hivis.model.utils_hivis")
                self.KVCache = importlib.import_module("hivis.model.kv_cache").KVCache
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__}

    def _begin(self):
        if self.device.type == "cuda":
            event = self.torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def _end(self, start):
        return start, self._begin()

    def _elapsed(self, pair):
        if self.device.type == "cuda":
            return pair[0].elapsed_time(pair[1]) / 1000.0
        return pair[1] - pair[0]

    def _synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def _allocate_cache(self, capacity):
        """Allocate only this request's prefix/output/tree budget; preserve RoPE config."""
        torch = self.torch
        cfg = self.target_decoder.config
        # In TF 4.51 this is the Qwen text config; 4.54 may use text_config.
        cfg = getattr(cfg, "text_config", cfg)
        layers = self.target_decoder.layers
        storage = []
        lengths = torch.zeros(len(layers) * 2, dtype=torch.long, device="cpu")
        cache = []
        for index, layer in enumerate(layers):
            weight = layer.self_attn.q_proj.weight
            block = torch.empty(
                (2, 1, cfg.num_key_value_heads, capacity,
                 cfg.hidden_size // cfg.num_attention_heads),
                dtype=weight.dtype, device=weight.device)
            storage.append(block)
            cache.append([self.KVCache(block[j], lengths[2 * index + j]) for j in range(2)])
        self.cache, self.cache_storage, self.cache_lengths = cache, storage, lengths

    def _suppress(self, logits, generation):
        if self.torch.isnan(logits).any() or self.torch.isposinf(logits).any():
            raise ValueError("target produced non-finite logits (NaN or positive infinity)")
        tokens = generation["suppress_tokens"]
        if tokens:
            if min(tokens) < 0 or max(tokens) >= logits.shape[-1]:
                raise ValueError("suppressed token is outside target vocabulary")
            if len(set(tokens)) == logits.shape[-1]:
                raise ValueError("all target vocabulary tokens are suppressed")
            logits[..., tokens] = -float("inf")
        if not self.torch.isfinite(logits).any(dim=-1).all():
            raise ValueError("target has no finite candidate after token suppression")
        return logits

    def _prefill_custom(self, inputs, generation):
        torch = self.torch
        ids = inputs["input_ids"]
        self.target_decoder.tree_mask = None
        self.target_decoder.tree_mode = None
        self.draft.reset_kv()
        self.draft.reset()
        self.rope_owner.rope_deltas = None
        capacity = ids.shape[1] + generation["max_new_tokens"] + self.total_token
        self._allocate_cache(capacity)
        if self.family == "vispec":
            embeds = self.target.model.embed_tokens(ids)
            pixel_values = inputs.get("pixel_values")
            if pixel_values is not None:
                image_features = self.target.visual(
                    pixel_values.to(self.target.visual.dtype), grid_thw=inputs["image_grid_thw"])
                mask = ids == self.target.config.image_token_id
                if int(mask.sum()) != image_features.shape[0]:
                    raise ValueError("Qwen image features and expanded image tokens disagree")
                embeds = embeds.masked_scatter(
                    mask.unsqueeze(-1).expand_as(embeds),
                    image_features.to(device=embeds.device, dtype=embeds.dtype))
            positions, delta = self.target.get_rope_index(
                ids, image_grid_thw=inputs.get("image_grid_thw"),
                attention_mask=inputs.get("attention_mask"))
            self.target.rope_deltas = delta
        else:
            embeds, positions = self.target(
                input_ids=ids, pixel_values=inputs.get("pixel_values"),
                image_grid_thw=inputs.get("image_grid_thw"),
                attention_mask=inputs.get("attention_mask"))
            delta = self.target.model.rope_deltas
        _, logits, hidden = self.model(
            input_ids=None if self.family == "hivis" else ids,
            inputs_embeds=embeds, past_key_values=self.cache,
            position_ids=positions, attention_mask=inputs.get("attention_mask"),
            output_orig=True)
        root = self._suppress(logits[:, -1].clone(), generation).argmax(-1, keepdim=True)
        return {"input_ids": ids.clone(), "draft_input_ids": ids.clone(),
                "root": root, "hidden": hidden, "embeds": embeds, "rope_delta": delta}

    def _draft_tree(self, state, first):
        torch = self.torch
        if first and self.family == "hivis":
            ids = state["input_ids"]
            text_positions = torch.arange(ids.shape[1], device=ids.device)[None]
            draft_ids, embeds, hidden, positions = self.utils.prune_image_tokens(
                ids, state["embeds"], state["hidden"],
                text_position_ids=text_positions, image_token_id=151655)
            state["draft_input_ids"] = draft_ids
            root_embed = self.draft.embed_tokens(state["root"])
            return self.draft.topK_genrate(
                hidden, torch.cat((draft_ids, state["root"]), dim=1), self.head, None,
                input_embeds=torch.cat((embeds, root_embed), dim=1),
                position_ids=positions)
        draft_ids = state["draft_input_ids"] if self.family == "hivis" else state["input_ids"]
        kwargs = {}
        if first and self.family == "vispec":
            kwargs = {"inputs_embeds": state["embeds"],
                      "image_mask": state["input_ids"] == self.target.config.image_token_id}
        return self.draft.topK_genrate(
            state["hidden"], torch.cat((draft_ids, state["root"]), dim=1),
            self.head, None, **kwargs)

    def _verify_tree(self, state, tree, generation):
        draft_tokens, retrieve, tree_mask, positions = tree
        self.target_decoder.tree_mask = tree_mask
        positions = continuation_positions(positions, state["input_ids"].shape[1],
                                           state["rope_delta"])
        _, logits, hidden = self.model(
            draft_tokens, output_orig=True, past_key_values=self.cache, position_ids=positions)
        logits = self._suppress(logits[0, retrieve].clone(), generation)
        padding = draft_tokens.new_full((1, 1), -1)
        candidates = self.torch.cat((draft_tokens, padding), dim=1)[0, retrieve]
        best, accepted, next_logits = self.utils.evaluate_posterior(logits, candidates, None)
        return int(best), int(accepted), int(next_logits.argmax()), hidden

    def _run_speculative(self, inputs, generation):
        cycles, events, output = [], [], []
        self._progress = {"tokens": output, "cycles": cycles}
        if generation["max_new_tokens"] == 0:
            return [], "length", [], {"prefill_seconds": 0.0, "decode_seconds": 0.0}
        prefill_start = self._begin()
        state = self._prefill_custom(inputs, generation)
        prefill_event = self._end(prefill_start)
        decode_start = self._begin()
        torch = self.torch
        reason = None
        try:
            while reason is None:
                cycle_start = self._begin()
                draft_start = self._begin()
                tree = self._draft_tree(state, not cycles)
                draft_event = self._end(draft_start)
                verify_start = self._begin()
                best, accepted, next_token, hidden = self._verify_tree(state, tree, generation)
                verify_event = self._end(verify_start)
                tree_tokens, retrieve, _, _ = tree
                cycle, reason = tree_cycle(
                    len(cycles), tree_tokens[0].tolist(), retrieve.tolist(),
                    best=best, accepted=accepted, next_token=next_token,
                    remaining=generation["max_new_tokens"] - len(output),
                    eos=generation["eos_token_ids"])
                committed = cycle["committed_token_ids"]
                output.extend(committed)
                cycles.append(cycle)
                # Only committed nodes survive the cache. Terminal EOS/cap may
                # trim a prefix that was fully verified before stopping.
                selected = retrieve[best, :len(committed)]
                previous_length = state["input_ids"].shape[1]
                compact_cache(self.cache_storage, self.cache_lengths,
                              previous_length=previous_length, tree_indices=selected)
                appended = tree_tokens[:, selected]
                state["input_ids"] = torch.cat((state["input_ids"], appended), dim=1)
                state["draft_input_ids"] = torch.cat((state["draft_input_ids"], appended), dim=1)
                state["hidden"] = hidden[:, selected]
                state["root"] = tree_tokens.new_tensor([[next_token]])
                events.append((draft_event, verify_event, self._end(cycle_start)))
        finally:
            self.target_decoder.tree_mask = None
        decode_event = self._end(decode_start)
        self._synchronize()
        for cycle, (draft, verify, total) in zip(cycles, events):
            cycle.update(draft_seconds=self._elapsed(draft), verify_seconds=self._elapsed(verify),
                         total_seconds=self._elapsed(total))
        return output, reason, cycles, {
            "prefill_seconds": self._elapsed(prefill_event),
            "decode_seconds": self._elapsed(decode_event),
        }

    def _run_ar(self, inputs, generation):
        """Greedy target-only decoding; native loads the unmodified TF target."""
        cycles, timing_events, output = [], [], []
        self._progress = {"tokens": output, "cycles": cycles}
        if generation["max_new_tokens"] == 0:
            return [], "length", [], {"prefill_seconds": 0.0, "decode_seconds": 0.0}
        torch = self.torch
        reason = None
        first_start = self._begin()
        if self.family == "native":
            owner = self.target if hasattr(self.target, "get_rope_index") else self.target.model
            owner.rope_deltas = None
            positions, delta = owner.get_rope_index(
                inputs["input_ids"], image_grid_thw=inputs.get("image_grid_thw"),
                attention_mask=inputs.get("attention_mask"))
            owner.rope_deltas = delta
            result = self.target(**inputs, position_ids=positions, use_cache=True, return_dict=True)
            cache = result.past_key_values
            logits = result.logits[:, -1]
        else:
            state = self._prefill_custom(inputs, generation)
            delta = state["rope_delta"]
            logits = None
        prefill_event = self._end(first_start)
        decode_start = self._begin()
        next_event = prefill_event
        while reason is None:
            if logits is None:
                token = int(state["root"].item())
            else:
                token = int(self._suppress(logits.clone(), generation).argmax())
            committed, reason = stop_prefix([token], generation["max_new_tokens"] - len(output),
                                            generation["eos_token_ids"])
            output.extend(committed)
            cycles.append(validate_cycle({
                "cycle_index": len(cycles), "proposed_token_ids": [], "accepted_token_ids": [],
                "proposal_count": 0, "correction_token_id": token,
                "committed_token_ids": committed,
            }))
            timing_events.append(next_event)
            if reason is not None:
                break
            start = self._begin()
            ids = torch.tensor([[token]], dtype=torch.long, device=self.device)
            prefix_length = inputs["input_ids"].shape[1] + len(output) - 1
            positions = continuation_positions(torch.zeros(1, dtype=torch.long, device=self.device),
                                               prefix_length, delta)
            if self.family == "native":
                result = self.target(
                    input_ids=ids, position_ids=positions, past_key_values=cache,
                    attention_mask=torch.ones((1, prefix_length + 1), dtype=torch.long, device=self.device),
                    cache_position=torch.tensor([prefix_length], device=self.device),
                    use_cache=True, return_dict=True)
                cache, logits = result.past_key_values, result.logits[:, -1]
            else:
                _, full_logits, _ = self.model(
                    ids, past_key_values=self.cache, position_ids=positions, output_orig=True)
                logits = full_logits[:, -1]
            next_event = self._end(start)
        if self.family != 'native' and hasattr(self, '_finish_round_cache'):
            self._finish_round_cache(output, state)
        decode_event = self._end(decode_start)
        self._synchronize()
        for cycle, event in zip(cycles, timing_events):
            seconds = self._elapsed(event)
            cycle.update(verify_seconds=seconds, total_seconds=seconds)
        return output, reason, cycles, {
            "prefill_seconds": self._elapsed(prefill_event),
            "decode_seconds": self._elapsed(decode_event),
        }

    def generate(self, request):
        """Prepare all history, decode once, and return a protocol-validated response."""
        self._progress = {"tokens": [], "cycles": []}
        self._progress_metadata = {}
        start = time.perf_counter()
        try:
            return self._generate(request, start)
        except Exception as error:
            if hasattr(self, 'round_cache'):
                self.round_cache.clear()
            tokens, cycles = self._progress["tokens"], self._progress["cycles"]
            partial = {"output_token_ids": list(tokens),
                       "output_text": self.processor.tokenizer.decode(
                           tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                       "metadata": self._progress_metadata,
                       "timings": {"total_seconds": time.perf_counter() - start}}
            raise BackendFailure(error, partial, cycles) from error

    def _generate(self, request, start):
        if request["generation"].get("repetition_penalty", 1.0) != 1.0:
            raise ValueError("Qwen adapters currently require repetition_penalty=1.0")
        if request["generation"].get("repetition_stop"):
            raise ValueError("Qwen adapters do not implement generation.repetition_stop")
        torch = self.torch
        if self.config.get('cross_turn_cache', False):
            from .round_cache import RoundCache
            if not hasattr(self, 'round_cache'):
                self.round_cache = RoundCache()
            self.round_cache.begin(request)
        messages, provenance = prepare_messages(request["messages"])
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [block["image"] for message in messages for block in message["content"]
                  if block["type"] == "image"]
        inputs = self.processor(text=[text], images=images or None, padding=False,
                                truncation=False, return_tensors="pt")
        processed = {key: tensor_provenance(inputs[key])
                     for key in ("pixel_values", "image_grid_thw") if key in inputs}
        inputs = inputs.to(self.device)
        generation = resolve_generation(request["generation"], self.generation_config)
        count = inputs["input_ids"].shape[1]
        reserve = self.depth + 2 if self.config["method"] != "ar" else 0
        if count + generation["max_new_tokens"] + reserve > self.config["max_context_tokens"]:
            raise ValueError(
                f"request needs {count} prompt + {generation['max_new_tokens']} output + "
                f"{reserve} draft-depth positions; exceeds max_context_tokens="
                f"{self.config['max_context_tokens']}; input was not truncated")
        image_processor = self.processor.image_processor
        processor_params = {
            key: getattr(image_processor, key, None)
            for key in ("min_pixels", "max_pixels", "patch_size", "temporal_patch_size",
                        "merge_size", "do_resize", "do_rescale", "rescale_factor",
                        "do_normalize", "image_mean", "image_std")
        }
        processor_params["use_fast"] = False
        if self.config.get('cross_turn_cache', False):
            grids = inputs['image_grid_thw'].tolist() if 'image_grid_thw' in inputs else []
            if len(grids) != len(provenance):
                raise ValueError('Image provenance/grid mismatch')
            self._round_image_keys = [
                (item['sha256'], tuple(grid), json_digest(processor_params))
                for item, grid in zip(provenance, grids)]
        metadata = {
            "comparison": {
                "target_revision": self.config["target_revision"],
                "dtype": self.config["dtype"], "attention": self.config["attention"],
                "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
                "resolved_generation": generation,
                "input_token_ids_sha256": json_digest(inputs["input_ids"].tolist()),
                "images": [{k: v for k, v in item.items() if k != "path"} for item in provenance],
                "processed_image_tensors": processed,
                "processor": processor_params,
                "chat_template": {"sha256": json_digest(self.processor.chat_template),
                                  "add_generation_prompt": True, "tokenize": False},
            },
            "execution": {
                "versions": self.versions, "device": str(self.device),
                "draft_revision": self.config.get("draft_revision"),
                "tree": None if self.config["method"] == "ar" else {
                    "total_token": self.total_token, "depth": self.depth, "top_k": self.top_k,
                },
                "history_policy": "complete history; fresh target and draft cache per request",
                "hivis_pruning": "each vision span and following token; draft only" if self.family == "hivis" else None,
                "timing_scope": (
                    "CUDA events on current stream; prefill includes vision and target. "
                    "SD cycle includes draft, verification and cache update; AR first cycle is prefill. "
                    "Decode excludes prefill; total wall time includes input processing and trace collection."),
            },
            "input": {
                "input_token_count": count, "image_count": len(images),
                "visual_token_count": int((inputs["input_ids"] == self.target.config.image_token_id).sum()),
                "image_grid_thw": inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else [],
                "image_provenance": provenance,
            },
        }
        self._progress_metadata = metadata
        with torch.inference_mode(), torch.cuda.device(self.device):
            if self.config["method"] == "ar":
                tokens, reason, cycles, timings = self._run_ar(inputs, generation)
            else:
                tokens, reason, cycles, timings = self._run_speculative(inputs, generation)
        output_text = self.processor.tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if self.config.get('cross_turn_cache', False):
            metadata['execution']['history_policy'] = 'complete history; verified trajectory-local prefix KV and image feature reuse'
            metadata['execution']['cross_turn_cache'] = dict(self.round_cache.stats)
        timings["total_seconds"] = time.perf_counter() - start
        response = make_response(self.config, request, tokens, output_text, reason,
                                 cycles, timings, metadata)
        return response, cycles
