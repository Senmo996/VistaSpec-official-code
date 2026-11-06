"""Pinned MMSpec MSD and its ViSkip policy, sharing a strict Qwen2.5 target.

The project supplies exact multimodal positions, bounded per-request caches and
common EOS/budget semantics. Tree construction and visual gating use upstream
code. This adapter does not use upstream heuristic repetition stopping.
"""
from __future__ import annotations

import importlib
from pathlib import Path
import sys

from .qwen import QwenBackend, compact_cache, continuation_positions, load_target_strict, tree_cycle
from ..contracts import validate_cycle
from ..runtime import stop_prefix


class MsdBackend(QwenBackend):
    def __init__(self, config):
        self.config = dict(config)
        supported = {"qwen-msd": {"ar", "msd", "msd_vskip"}, "qwen-msd-native": {"ar"}}
        if config["backend"] not in supported or config["method"] not in supported[config["backend"]]:
            raise ValueError("Unsupported MSD backend/method")
        for name, default in {"dtype": "float32", "attention": "eager", "max_context_tokens": 4096,
                              "max_pixels": 262144, "min_pixels": 3136,
                              "visual_attn_threshold": 0.35, "visual_probe_interval": 1}.items():
            self.config.setdefault(name, default)
        if self.config["dtype"] != "float32" or self.config["attention"] != "eager":
            raise ValueError("The selected MSD experiment requires FP32 eager attention")
        if not 1 <= self.config["max_context_tokens"] <= 32768:
            raise ValueError("MSD context must stay within the checkpoint's declared 32768 positions")
        if not 0 <= self.config["visual_attn_threshold"] <= 1 or type(self.config["visual_probe_interval"]) is not int or self.config["visual_probe_interval"] < 1:
            raise ValueError("Invalid ViSkip gate configuration")
        self.total_token, self.depth, self.top_k = (config.get(k, d) for k, d in
                                                   [("total_token", 59), ("depth", 5), ("top_k", 10)])
        if (any(type(x) is not int for x in (self.total_token, self.depth, self.top_k))
                or self.total_token < 2 or self.depth < 0 or self.top_k < 1
                or self.total_token - 1 > self.top_k + self.depth * self.top_k ** 2):
            raise ValueError("Invalid MSD tree configuration")
        import torch
        import transformers
        from transformers import AutoProcessor, GenerationConfig, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device(config.get("device", "cuda:0"))
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("MSD requires one explicit CUDA device")
        target_path = str(Path(config["target_path"]).resolve())
        self.processor = AutoProcessor.from_pretrained(target_path, local_files_only=True, use_fast=False,
            min_pixels=self.config["min_pixels"], max_pixels=self.config["max_pixels"])
        self.generation_config = GenerationConfig.from_pretrained(target_path, local_files_only=True)
        load = dict(torch_dtype=torch.float32, device_map={"": str(self.device)},
                    attn_implementation="eager", local_files_only=True)
        self.placement = None
        if config.get("target_split_layer") is not None:
            if self.device != torch.device("cuda:0"):
                raise ValueError("Paired Qwen primary must be cuda:0")
            load["device_map"] = {"": "cpu"}
        self.family = "native" if config["backend"] == "qwen-msd-native" else "msd"
        if self.family == "native":
            self.target = self.model = load_target_strict(Qwen2_5_VLForConditionalGeneration, target_path, **load).eval()
            self._place_target()
        else:
            repo = Path(__file__).resolve().parents[2] / "third_party/MMSpec"
            sys.path.insert(0, str(repo))
            from method.eagle.modeling_qwen2_5_vl_kv import Qwen2_5_VLForConditionalGeneration as Target
            from method.msd.cnets import Model as Draft
            from method.msd.configs import Qwen2VLConfig
            from method.msd_vskip.ea_model import EaModel as Wrapper
            self.target = load_target_strict(Target, target_path, **load).eval()
            self._place_target()
            self.target_decoder, self.rope_owner = self.target.model, self.target
            self.head = self.target.lm_head
            self.utils = importlib.import_module("method.msd.utils")
            self.utils.temp_cache.use_msd = True
            self.KVCache = importlib.import_module("method.msd.kv_cache").KVCache
            # The AR path has no draft parameters, but uses the same custom target.
            self.draft = None
            if config["method"] != "ar":
                draft_path = Path(config["draft_path"]).resolve()
                draft_config = Qwen2VLConfig.from_pretrained(str(draft_path), local_files_only=True)
                self.draft = Draft(draft_config, bias=True, total_tokens=self.total_token,
                                   depth=self.depth, top_k=self.top_k).eval()
                state = torch.load(draft_path / "pytorch_model.bin", map_location="cpu", weights_only=True)
                self.draft.load_state_dict(state, strict=True)
                del state
                self.draft.to(device=self.device, dtype=torch.float32)
                self.draft.init_tree()
            # Bypass upstream's permissive loader; retain its forward/gate helpers.
            self.model = Wrapper.__new__(Wrapper)
            torch.nn.Module.__init__(self.model)
            self.model.base_model, self.model.ea_layer = self.target, self.draft
            self.model.config, self.model._lm_head = self.target.config, self.head
            self.model._is_qwen2vl, self.model._is_hf_llava = True, False
            self.model.eval()
        if self.placement is not None:
            self.placement.bind_forward(self.model)
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__}

    def _place_target(self):
        if self.config.get("target_split_layer") is not None:
            from .qwen_placement import QwenTwoDevicePlacement
            self.placement = QwenTwoDevicePlacement(self.target, self.config["target_split_layer"])

    def _synchronize(self):
        super()._synchronize()
        if getattr(self, "placement", None) is not None:
            self.torch.cuda.synchronize(self.placement.secondary)

    def release_idle_resources(self):
        # Every request uses a fresh complete-history cache. Release references
        # before the next allocation so old/new prefix buffers do not overlap.
        if self.family != "native":
            self.target_decoder.tree_mask = None
            for name in ("cache", "cache_storage", "cache_lengths"):
                if hasattr(self, name):
                    delattr(self, name)
            if self.draft is not None:
                self.draft.reset_kv()
                self.draft.reset()

    def _prefill_custom(self, inputs, generation):
        ids = inputs["input_ids"]
        self.target_decoder.tree_mask = None
        self.target_decoder.tree_mode = None
        if self.draft is not None:
            self.draft.reset_kv()
            self.draft.reset()
        self.target.rope_deltas = None
        self._allocate_cache(ids.shape[1] + generation["max_new_tokens"] + self.total_token)
        embeds = self.target.model.embed_tokens(ids)
        if inputs.get("pixel_values") is not None:
            features = self.target.visual(inputs["pixel_values"].to(self.target.visual.dtype),
                                          grid_thw=inputs["image_grid_thw"])
            mask = ids == self.target.config.image_token_id
            if int(mask.sum()) != features.shape[0]:
                raise ValueError("Expanded visual token count differs from image features")
            embeds = embeds.masked_scatter(mask.unsqueeze(-1).expand_as(embeds), features.to(embeds))
        positions, delta = self.target.get_rope_index(ids, image_grid_thw=inputs.get("image_grid_thw"),
                                                     attention_mask=inputs.get("attention_mask"))
        self.target.rope_deltas = delta
        _, logits, hidden = self.model(inputs_embeds=embeds, past_key_values=self.cache,
            position_ids=positions, attention_mask=inputs.get("attention_mask"), output_orig=True)
        root = self._suppress(logits[:, -1].clone(), generation).argmax(-1, keepdim=True)
        return {"input_ids": ids.clone(), "root": root, "hidden": hidden,
                "embeds": embeds, "rope_delta": delta}

    def _draft_tree(self, state, first):
        return self.draft.topK_genrate(state["hidden"],
            self.torch.cat((state["input_ids"], state["root"]), dim=1), self.head, None,
            inputs_embeds=state["embeds"] if first else None)

    def _verify_msd(self, state, tree, generation, probe):
        tokens, retrieve, mask, positions = tree
        self.target_decoder.tree_mask = mask
        positions = continuation_positions(positions, state["input_ids"].shape[1], state["rope_delta"])
        result, logits, hidden = self.model(tokens, output_orig=True, past_key_values=self.cache,
                                            position_ids=positions, output_attentions=probe)
        logits = self._suppress(logits[0, retrieve].clone(), generation)
        candidates = self.torch.cat((tokens, tokens.new_full((1, 1), -1)), dim=1)[0, retrieve]
        best, accepted, next_logits = self.utils.evaluate_posterior(logits, candidates, None)
        return int(best), int(accepted), int(next_logits.argmax()), hidden, result

    def _run_speculative(self, inputs, generation):
        cycles, events, output = [], [], []
        self._progress = {"tokens": output, "cycles": cycles}
        if generation["max_new_tokens"] == 0:
            return [], "length", [], {"prefill_seconds": 0.0, "decode_seconds": 0.0}
        torch = self.torch
        start = self._begin()
        state = self._prefill_custom(inputs, generation)
        prefill = self._end(start)
        decode_start = self._begin()
        visual = self.model._build_visual_key_mask(inputs["input_ids"])
        gated = self.config["method"] == "msd_vskip" and bool(visual.any())
        reason, iteration, pending = None, 0, None
        try:
            while reason is None:
                cycle_start = self._begin()
                ds = self._begin()
                tree = pending if pending is not None else self._draft_tree(state, iteration == 0)
                draft_event = self._end(ds)
                pending = None
                vs = self._begin()
                probe = gated and iteration % self.config["visual_probe_interval"] == 0
                best, accepted, next_token, hidden, result = self._verify_msd(state, tree, generation, probe)
                verify_event = self._end(vs)
                tokens, retrieve, _, _ = tree
                cycle, reason = tree_cycle(len(cycles), tokens[0].tolist(), retrieve.tolist(),
                    best=best, accepted=accepted, next_token=next_token,
                    remaining=generation["max_new_tokens"] - len(output), eos=generation["eos_token_ids"])
                committed = cycle["committed_token_ids"]
                output.extend(committed)
                cycles.append(cycle)
                selected = retrieve[best, :len(committed)]
                compact_cache(self.cache_storage, self.cache_lengths,
                              previous_length=state["input_ids"].shape[1], tree_indices=selected)
                state["input_ids"] = torch.cat((state["input_ids"], tokens[:, selected]), dim=1)
                state["hidden"], state["root"] = hidden[:, selected], tokens.new_tensor([[next_token]])
                if hasattr(self, '_retain_committed_hidden'):
                    self._retain_committed_hidden(state["hidden"])
                ratio = self.model._visual_attention_ratio(result.attentions, visual,
                    query_index=int(retrieve[best, accepted])) if probe else None
                cycle["visual_attention_ratio"] = ratio
                cycle["visual_gate_hit"] = bool(probe and ratio >= self.config["visual_attn_threshold"])
                # Preserve MMSpec's scheduling: draft the next tree before the
                # gate, then replace that draft after a forced AR step on a hit.
                # Both MSD paths omit only work after a known terminal EOS/cap.
                post_draft = None
                if reason is None:
                    ds = self._begin()
                    pending = self._draft_tree(state, False)
                    post_draft = self._end(ds)
                    cycle["prefetched_tree_token_ids"] = pending[0][0].tolist()
                events.append((draft_event, verify_event, self._end(cycle_start), post_draft))
                if reason is None and cycle["visual_gate_hit"]:
                    ar_start = self._begin()
                    token = int(state["root"].item())
                    committed, reason = stop_prefix([token], generation["max_new_tokens"] - len(output), generation["eos_token_ids"])
                    output.extend(committed)
                    ar_cycle = validate_cycle({"cycle_index": len(cycles), "proposed_token_ids": [],
                        "accepted_token_ids": [], "proposal_count": 0, "correction_token_id": token,
                        "committed_token_ids": committed, "viskip_forced_ar": True})
                    cycles.append(ar_cycle)
                    forced_event, replace_event = None, None
                    if reason is None:
                        self.target_decoder.tree_mask = None
                        positions = continuation_positions(torch.zeros(1, device=self.device, dtype=torch.long),
                            state["input_ids"].shape[1], state["rope_delta"])
                        fs = self._begin()
                        _, logits, hidden = self.model(state["root"], past_key_values=self.cache,
                                                        position_ids=positions, output_orig=True)
                        forced_event = self._end(fs)
                        state["input_ids"] = torch.cat((state["input_ids"], state["root"]), dim=1)
                        state["hidden"] = hidden
                        if hasattr(self, '_retain_committed_hidden'):
                            self._retain_committed_hidden(hidden)
                        state["root"] = self._suppress(logits[:, -1].clone(), generation).argmax(-1, keepdim=True)
                        ds = self._begin()
                        pending = self._draft_tree(state, False)
                        replace_event = self._end(ds)
                        ar_cycle["replacement_tree_token_ids"] = pending[0][0].tolist()
                    events.append((None, forced_event, self._end(ar_start), replace_event))
                iteration += 1
        finally:
            self.target_decoder.tree_mask = None
        if hasattr(self, '_finish_round_cache'):
            self._finish_round_cache(output, state)
        decode = self._end(decode_start)
        self._synchronize()
        for cycle, (draft, verify, total, prefetch) in zip(cycles, events):
            cycle.update(draft_seconds=sum(self._elapsed(e) for e in (draft, prefetch) if e is not None),
                         verify_seconds=self._elapsed(verify) if verify is not None else 0.0,
                         total_seconds=self._elapsed(total))
        return output, reason, cycles, {"prefill_seconds": self._elapsed(prefill), "decode_seconds": self._elapsed(decode)}

    def _generate(self, request, start):
        devices = [self.device] + ([self.placement.secondary] if self.placement is not None else [])
        for device in devices:
            self.torch.cuda.reset_peak_memory_stats(device)
        response, cycles = super()._generate(request, start)
        response["metadata"]["execution"].update(
            peak_allocated_bytes=self.torch.cuda.max_memory_allocated(self.device),
            peak_reserved_bytes=self.torch.cuda.max_memory_reserved(self.device),
            placement=self.placement.metadata if self.placement is not None else {"kind": "single_cuda_device"},
            device_memory={str(d): {"peak_allocated_bytes": self.torch.cuda.max_memory_allocated(d),
                                   "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(d)} for d in devices},
            msd_implementation="MMSpec/290486861eabd746075ca776adb66175636c1fc0 + archived multi-image patch",
            draft_loading="strict=True; weights_only=True" if self.config["method"] != "ar" else None,
            viskip={"enabled": self.config["method"] == "msd_vskip",
                    "visual_attn_threshold": self.config["visual_attn_threshold"],
                    "visual_probe_interval": self.config["visual_probe_interval"],
                    "schedule": "upstream prefetch, optional forced AR and replacement draft"},
            stopping="common EOS/token budget; no upstream heuristic repetition stop; omit terminal prefetch")
        return response, cycles
