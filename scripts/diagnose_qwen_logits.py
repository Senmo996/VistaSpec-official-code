#!/usr/bin/env python3
"""Inspect target argmax differences at identical AR/tree prefixes; no output repair."""
import json
import os
from pathlib import Path
import sys
import signal
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(run_dir):
    run_dir = Path(run_dir).resolve()
    run = json.loads((run_dir / "run.json").read_text())
    results = run_dir / "results"
    results.mkdir(exist_ok=True)
    summary = {"run_tag": run["run_tag"], "run_type": "debug", "exit_code": 1,
               "conclusion": "failed", "log": run["log"], "status_file": run["status_file"]}
    def deadline(_signum, _frame):
        raise TimeoutError("diagnostic wall time exceeded or interrupted")
    signal.signal(signal.SIGALRM, deadline)
    signal.signal(signal.SIGTERM, deadline)
    signal.alarm(int(run["budget"]["total_seconds"]))
    try:
        import torch
        from sdbench.backends.qwen import QwenBackend
        from sdbench.contracts import validate_request
        assert os.environ["CUDA_VISIBLE_DEVICES"] == run["gpu_uuid"]
        torch.backends.cuda.matmul.allow_tf32 = False
        backend = QwenBackend(run["config"])
        diagnostic_dtype = run.get("diagnostic_dtype", "bfloat16")
        if diagnostic_dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("unsupported diagnostic dtype")
        if diagnostic_dtype != "bfloat16":
            if diagnostic_dtype == "float32":
                # Avoid a transient GPU copy of both weight precisions and
                # allocator-held BF16 blocks on a shared device.
                backend.model.to(device="cpu", dtype=torch.float32)
                torch.cuda.empty_cache()
                backend.model.to(device=backend.device)
            else:
                backend.model.to(dtype=getattr(torch, diagnostic_dtype))
            backend.config["dtype"] = diagnostic_dtype
        # This separate projection is never used to choose a generated token.
        head_weight_fp32 = backend.head.weight.detach().float()
        phase = {"name": "ar", "hidden": None, "selected_logits": None}
        ar_hidden, ar_logits, events = [], [], []

        def head_hook(_module, args, _output):
            if phase["name"] in {"ar", "verify"}:
                phase["hidden"] = args[0].detach()

        hook = backend.head.register_forward_hook(head_hook)
        original_suppress = backend._suppress

        def suppress(logits, generation):
            value = original_suppress(logits, generation)
            if phase["name"] == "ar":
                ar_hidden.append(phase["hidden"][:, -1].clone())
                ar_logits.append(value[0].detach().clone())
            elif phase["name"] == "verify":
                phase["selected_logits"] = value.detach().clone()
            return value

        backend._suppress = suppress
        original_draft, original_verify = backend._draft_tree, backend._verify_tree

        def draft(state, first):
            phase["name"] = "draft"
            return original_draft(state, first)

        def top(logits):
            values, indices = logits.float().topk(8)
            return [{"token_id": i, "logit": v} for i, v in zip(indices.tolist(), values.tolist())]

        def project(hidden):
            value = torch.nn.functional.linear(hidden.float(), head_weight_fp32)[0]
            suppressed = phase["generation"]["suppress_tokens"]
            if suppressed:
                value[suppressed] = -float("inf")
            return value

        def verify(state, tree, generation):
            phase["name"] = "verify"
            phase["generation"] = generation
            best, accepted, next_token, hidden = original_verify(state, tree, generation)
            node = int(tree[1][best, accepted])
            generated_prefix = (state["input_ids"][0, phase["prompt_length"]:].tolist() +
                                tree[0][0, tree[1][best, :accepted + 1]].tolist())
            index = len(generated_prefix)
            same_prefix = generated_prefix == phase["reference_tokens"][:index]
            event = {"request_id": phase["request_id"], "cycle_index": len(events),
                     "prediction_index": index, "node": node, "accepted": accepted,
                     "same_prefix_as_ar": same_prefix, "tree_token_id": next_token,
                     "tree_top": top(phase["selected_logits"][best, accepted])}
            if same_prefix and index < len(ar_logits):
                tree_hidden = phase["hidden"][:, node]
                event.update(
                    ar_token_id=int(ar_logits[index].argmax()), ar_top=top(ar_logits[index]),
                    ar_fp32_head_top=top(project(ar_hidden[index])),
                    tree_fp32_head_top=top(project(tree_hidden)),
                    hidden_max_abs_difference=float((ar_hidden[index].float() - tree_hidden.float()).abs().max()),
                    hidden_mean_abs_difference=float((ar_hidden[index].float() - tree_hidden.float()).abs().mean()),
                )
                if (run.get("compare_contiguous", False) and not events
                        and event["ar_token_id"] != next_token):
                    # Reuse the untouched prefill prefix. Restore all tree KV
                    # writes before returning to the real SD loop.
                    prefix_length = state["input_ids"].shape[1]
                    tree_length = tree[0].shape[1]
                    saved_tail = [s[..., prefix_length:prefix_length + tree_length, :].clone()
                                  for s in backend.cache_storage]
                    saved_lengths = backend.cache_lengths.clone()
                    saved_mask = backend.target_decoder.tree_mask
                    selected = tree[1][best, :accepted + 1]
                    path_ids = tree[0][:, selected]
                    from sdbench.backends.qwen import continuation_positions
                    positions = continuation_positions(
                        tree[3][selected], prefix_length, state["rope_delta"])
                    event["selected_nodes"] = selected.tolist()
                    event["selected_input_ids"] = path_ids[0].tolist()
                    event["tree_leaf_allowed_nodes"] = torch.where(
                        saved_mask[0, 0, node] != 0)[0].tolist()
                    try:
                        backend.target_decoder.tree_mask = None
                        for mode in ("contiguous_block", "sequential_tokens"):
                            backend.cache_lengths.fill_(prefix_length)
                            if mode == "contiguous_block":
                                _, variant_logits, _ = backend.model(
                                    path_ids, output_orig=True, past_key_values=backend.cache,
                                    position_ids=positions)
                            else:
                                for j in range(path_ids.shape[1]):
                                    _, variant_logits, _ = backend.model(
                                        path_ids[:, j:j + 1], output_orig=True,
                                        past_key_values=backend.cache,
                                        position_ids=positions[:, :, j:j + 1])
                            variant_hidden = phase["hidden"][:, -1].clone()
                            variant_logits = original_suppress(variant_logits[:, -1].clone(), generation)[0]
                            event[mode] = {
                                "top": top(variant_logits),
                                "fp32_head_top": top(project(variant_hidden)),
                                "hidden_max_difference_from_tree": float(
                                    (variant_hidden.float() - tree_hidden.float()).abs().max()),
                                "hidden_mean_difference_from_tree": float(
                                    (variant_hidden.float() - tree_hidden.float()).abs().mean()),
                                "hidden_max_difference_from_ar": float(
                                    (variant_hidden.float() - ar_hidden[index].float()).abs().max()),
                            }
                    finally:
                        for storage, tail in zip(backend.cache_storage, saved_tail):
                            storage[..., prefix_length:prefix_length + tree_length, :].copy_(tail)
                        backend.cache_lengths.copy_(saved_lengths)
                        backend.target_decoder.tree_mask = saved_mask
            events.append(event)
            return best, accepted, next_token, hidden

        backend._draft_tree, backend._verify_tree = draft, verify
        requests = [validate_request(json.loads(line)) for line in (run_dir / "requests.jsonl").read_text().splitlines()]
        if len(requests) > 2 or any(r["generation"]["max_new_tokens"] > 32 for r in requests):
            raise ValueError("diagnostic budget is two requests, max 32 tokens each")
        for request in requests:
            ar_hidden.clear()
            ar_logits.clear()
            events.clear()
            phase.update(name="ar", request_id=request["request_id"])
            backend.config["method"] = "ar"
            with torch.inference_mode():
                ar_response, ar_cycles = backend.generate(request)
            phase.update(reference_tokens=ar_response["output_token_ids"],
                         prompt_length=ar_response["metadata"]["input"]["input_token_count"],
                         name="prefill")
            backend.config["method"] = "vispec"
            with torch.inference_mode():
                sd_response, sd_cycles = backend.generate(request)
            record = {"request": request, "ar": {"response": ar_response, "cycles": ar_cycles},
                      "sd": {"response": sd_response, "cycles": sd_cycles}, "events": events,
                      "diagnostic_policy": {
                          "model_dtype": diagnostic_dtype,
                          "checkpoint_load": "BF16 weights then cast to diagnostic dtype",
                          "head": "FP32 head computed for inspection only; not used to choose tokens"},
                      }
            with (results / f"{request['request_id']}.json").open("x") as output:
                json.dump(record, output, ensure_ascii=False, indent=2, allow_nan=False)
            print(json.dumps({"request_id": request["request_id"],
                              "equal": ar_response["output_token_ids"] == sd_response["output_token_ids"],
                              "aligned_predictions": sum(e["same_prefix_as_ar"] for e in events)}), flush=True)
        hook.remove()
        summary.update(exit_code=0, conclusion="diagnostics_collected_not_a_correctness_pass",
                       request_count=len(requests), results="results/")
    except Exception as error:
        import traceback
        summary.update(error_type=type(error).__name__, error=str(error))
        traceback.print_exc()
    summary["finished_at"] = datetime.now().astimezone().isoformat()
    signal.alarm(0)
    with (run_dir / "summary.json").open("x") as output:
        json.dump(summary, output, indent=2, ensure_ascii=False)
    return summary["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
