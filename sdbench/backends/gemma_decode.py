"""Greedy target verification around DeepSpec's unchanged proposal/cache callbacks."""
from __future__ import annotations

import time
from types import SimpleNamespace

import torch

from sdbench.contracts import validate_cycle
from sdbench.repetition import RepetitionStop
from sdbench.runtime import stop_prefix


class DeviceClock:
    """CUDA events resolve once at the end; CPU fixtures use monotonic wall time."""
    def __init__(self, device, *, detailed=True):
        self.cuda = device.type == "cuda"
        self.detailed = detailed
        self.starts = {}
        self.ends = {}

    def begin(self, name):
        if not self.detailed and name not in ("prefill", "decode"):
            return
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.starts[name] = event
        else:
            self.starts[name] = time.perf_counter()

    def end(self, name):
        if not self.detailed and name not in ("prefill", "decode"):
            return
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.ends[name] = event
        else:
            self.ends[name] = time.perf_counter()

    def resolve(self):
        if self.cuda:
            torch.cuda.synchronize()
            return {name: self.starts[name].elapsed_time(end) / 1000 for name, end in self.ends.items()}
        return {name: end - self.starts[name] for name, end in self.ends.items()}


def capture_partial_timings(progress):
    """Resolve existing timers after failure without replacing the original error."""
    clock = progress.get("clock")
    if clock is None:
        return {}
    wall = time.perf_counter() - progress["started"]
    timings = {"model_seconds": wall, "prefill_seconds": None, "decode_seconds": None}
    try:
        for name in list(clock.starts):
            if name not in clock.ends:
                clock.end(name)
        measured = clock.resolve()
        timings.update(prefill_seconds=measured.get("prefill"), decode_seconds=measured.get("decode"))
        for index, cycle in enumerate(progress["cycles"]):
            cycle["draft_seconds"] = (measured.get(f"draft_{index}", 0.0)
                                       + measured.get(f"update_{index}", 0.0) if clock.detailed else None)
            cycle["verify_seconds"] = measured.get(f"verify_{index}", 0.0) if clock.detailed else None
            cycle["total_seconds"] = measured.get(f"cycle_{index}")
    except Exception as error:
        progress["timing_error"] = {"type": type(error).__name__, "message": str(error)}
    return timings


def validate_target_logits(logits):
    if bool(torch.isnan(logits).any()) or bool(torch.isposinf(logits).any()):
        raise ValueError("target logits contain NaN or positive infinity")
    if not bool(torch.isfinite(logits).any(dim=-1).all()):
        raise ValueError("target logits contain no finite candidate")


class FiniteLogitsProcessor:
    """Apply the same validity boundary to native generate and explicit loops."""
    def __call__(self, input_ids, scores):
        validate_target_logits(scores)
        return scores


def _target_tokens(logits, suppress, *, history=None, candidates=None, repetition_penalty=1.0):
    """Apply the HF penalty once per token, using each row's causal prefix.

    `history` contains only committed input. Verification row j additionally
    sees candidates through j, never future draft tokens or stale output slots.
    """
    if suppress or repetition_penalty != 1.0:
        logits = logits.clone()
    if repetition_penalty != 1.0:
        if history is None or (candidates is None and logits.shape[1] != 1):
            raise ValueError("repetition penalty requires an explicit causal history")
        for index in range(logits.shape[1]):
            prefix = history if candidates is None else torch.cat((history, candidates[:, :index+1]), dim=1)
            scores = logits[:, index, :]
            gathered = scores.gather(1, prefix)
            penalized = torch.where(gathered < 0, gathered * repetition_penalty,
                                    gathered / repetition_penalty)
            scores.scatter_(1, prefix, penalized)
    if suppress:
        logits[..., suppress] = -torch.inf
    validate_target_logits(logits)
    return logits.argmax(dim=-1)


@torch.inference_mode()
def decode_greedy(target, inputs, generation, *, proposer=None, cache_factory=None, progress=None,
                  detailed_timing=True):
    """Batch-one greedy SD, preserving complete multimodal prefill and strict caps.

    A cycle commits root + accepted draft prefix. Its correction/bonus becomes the
    following root; no token is counted twice. DeepSpec callbacks own draft state.
    """
    if type(detailed_timing) is not bool:
        raise ValueError("detailed_timing must be a boolean")
    input_ids = inputs["input_ids"]
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Gemma decode requires batch size one")
    budget = generation["max_new_tokens"]
    if budget == 0:
        return {"tokens": [], "cycles": [], "stop_reason": "length",
                "timings": {"prefill_seconds": 0.0, "decode_seconds": 0.0, "model_seconds": 0.0}}
    if cache_factory is None:
        from transformers import DynamicCache
        # Without config this cache stores all keys, enabling exact rollback.
        cache_factory = DynamicCache
    cache = cache_factory()
    cycles, tokens = [], []
    if progress is not None:
        progress.update(tokens=tokens, cycles=cycles)
    eos, suppress = generation["eos_token_ids"], generation["suppress_tokens"]
    penalty = generation.get("repetition_penalty", 1.0)
    rule = generation.get("repetition_stop")
    repetition = RepetitionStop(rule) if rule else None
    prompt_length = input_ids.shape[1]
    block = int(proposer.max_proposal_tokens) if proposer else 0
    output_ids = input_ids.new_empty((1, prompt_length + budget + block + 2))
    output_ids[:, :prompt_length] = input_ids
    positions = torch.arange(output_ids.shape[1], device=input_ids.device).unsqueeze(0)
    clock = DeviceClock(input_ids.device, detailed=detailed_timing)
    if input_ids.device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    if progress is not None:
        progress.update(clock=clock, started=started)
    clock.begin("prefill")
    prefill_inputs = {**inputs, "position_ids": positions[:, :prompt_length]}
    output = target(**prefill_inputs, past_key_values=cache, use_cache=True,
                    output_hidden_states=proposer is not None, logits_to_keep=1)
    root = _target_tokens(output.logits[:, -1:], suppress, history=input_ids,
                          repetition_penalty=penalty)
    output_ids[:, prompt_length:prompt_length + 1] = root
    clock.end("prefill")
    clock.begin("decode")
    start, context = prompt_length, None
    stop_reason = None
    while stop_reason is None:
        index = len(cycles)
        pending_update = None
        clock.begin(f"cycle_{index}")
        root_id = int(output_ids[0, start].item())
        remaining = budget - len(tokens)
        if (root_id in eos or remaining == 1
                or (repetition is not None and repetition.peek(root_id))):
            committed, stop_reason = stop_prefix([root_id], remaining, eos, repetition)
            cycle = {"cycle_index": index, "proposal_count": 0, "proposed_token_ids": [],
                     "accepted_token_ids": [], "root_token_id": root_id,
                     "committed_token_ids": committed}
        elif proposer is None:
            cycle = {"cycle_index": index, "proposal_count": 0, "proposed_token_ids": [],
                     "accepted_token_ids": [], "root_token_id": root_id,
                     "committed_token_ids": [root_id]}
            if repetition is not None:
                repetition.push(root_id)
            clock.begin(f"verify_{index}")
            output = target(input_ids=output_ids[:, start:start + 1],
                            attention_mask=torch.ones((1, start + 1), dtype=torch.long, device=input_ids.device),
                            position_ids=positions[:, start:start + 1],
                            past_key_values=cache, use_cache=True, logits_to_keep=1)
            next_token = _target_tokens(output.logits[:, -1:], suppress,
                                        history=output_ids[:, :start+1], repetition_penalty=penalty)
            output_ids[:, start + 1:start + 2] = next_token
            clock.end(f"verify_{index}")
            start += 1
        else:
            clock.begin(f"draft_{index}")
            if context is None:
                context = proposer._init_context(
                    initial_output=output, output_ids=output_ids,
                    position_ids=positions, num_input_tokens=prompt_length)
            proposal = proposer._propose(context=context, output_ids=output_ids,
                                         position_ids=positions, start=start, stop_token_ids=eos)
            clock.end(f"draft_{index}")
            candidates = proposal.verify_input_ids
            if candidates.shape != (1, proposal.draft_token_count + 1):
                raise ValueError("invalid proposal shape")
            if int(candidates[0, 0].item()) != root_id:
                raise ValueError("draft replaced the target-selected root")
            clock.begin(f"verify_{index}")
            output = target(input_ids=candidates,
                            attention_mask=torch.ones((1, start + candidates.shape[1]),
                                                      dtype=torch.long, device=input_ids.device),
                            position_ids=positions[:, start:start + candidates.shape[1]],
                            past_key_values=cache, use_cache=True, output_hidden_states=True)
            predictions = _target_tokens(output.logits, suppress, history=output_ids[:, :start],
                                          candidates=candidates, repetition_penalty=penalty)
            accepted = int((candidates[:, 1:] == predictions[:, :-1]).long().cumprod(1).sum().item())
            next_token = predictions[:, accepted:accepted + 1]
            clock.end(f"verify_{index}")
            proposed = candidates[0, 1:].tolist()
            accepted_tokens = proposed[:accepted]
            committed, stop_reason = stop_prefix([root_id] + accepted_tokens, remaining, eos, repetition)
            tail = int(next_token.item())
            cycle = {
                "cycle_index": index, "proposal_kind": "block" if getattr(proposer, "is_block", False) else "linear",
                "proposal_count": len(proposed), "proposed_token_ids": proposed,
                "accepted_token_ids": accepted_tokens, "root_token_id": root_id,
                "committed_token_ids": committed,
                "bonus_token_id" if accepted == len(proposed) and proposed else "correction_token_id": tail,
            }
            if stop_reason is None:
                pending_update = (candidates, accepted, next_token, output)
        tokens.extend(cycle["committed_token_ids"])
        cycles.append(cycle)
        if pending_update is not None:
            # Record verified output before any cache mutation, so failed rollback
            # or draft update cannot erase already committed evidence.
            candidates, accepted, next_token, output = pending_update
            count = accepted + 1
            output_ids[:, start:start + count] = candidates[:, :count]
            output_ids[:, start + count:start + count + 1] = next_token
            start += count
            cache.crop(start)
            # EAGLE aligns target feature i with token i+1. DFlash uses the
            # accepted target features directly. Retain upstream conventions.
            verification = SimpleNamespace(
                target_output=output, accepted_draft_tokens=accepted,
                next_token=next_token.squeeze(1),
                committed_tokens=torch.cat((candidates[:, 1:accepted + 1], next_token), dim=1))
            clock.begin(f"update_{index}")
            proposer._update(context, verification)
            clock.end(f"update_{index}")
        clock.end(f"cycle_{index}")
    clock.end("decode")
    measured = clock.resolve()
    model_seconds = time.perf_counter() - started
    for index, cycle in enumerate(cycles):
        cycle["draft_seconds"] = (measured.get(f"draft_{index}", 0.0) + measured.get(f"update_{index}", 0.0)
                                  if detailed_timing else None)
        cycle["verify_seconds"] = measured.get(f"verify_{index}", 0.0) if detailed_timing else None
        cycle["total_seconds"] = measured.get(f"cycle_{index}")
        cycles[index] = validate_cycle(cycle)
    return {"tokens": tokens, "cycles": cycles, "stop_reason": stop_reason,
            "timings": {"prefill_seconds": measured["prefill"], "decode_seconds": measured["decode"],
                        "model_seconds": model_seconds}}
