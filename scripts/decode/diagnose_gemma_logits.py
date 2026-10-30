#!/usr/bin/env python3
"""Inspect Gemma target predictions at equal prefixes without changing decoding."""
import json
import os
from pathlib import Path
import signal
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(run_dir):
    run_dir = Path(run_dir).resolve()
    run = json.loads((run_dir / "run.json").read_text())
    results = run_dir / "results"
    results.mkdir()
    summary = {"run_tag": run["run_tag"], "run_type": "debug", "exit_code": 1,
               "conclusion": "failed", "log": run["log"], "status_file": run["status_file"]}

    def deadline(_signum, _frame):
        raise TimeoutError("diagnostic deadline or termination")

    signal.signal(signal.SIGALRM, deadline)
    signal.signal(signal.SIGTERM, deadline)
    signal.alarm(int(run["budget"]["total_seconds"]))
    try:
        from scripts.decode.run_decode_matrix import wait_gpu
        with (ROOT / run["wait_log"]).open("x") as wait_log:
            wait_gpu(run["gpu_uuid"], 35000, 60, wait_log)
        import torch
        from sdbench.backends.gemma import GemmaBackend
        from sdbench.backends import gemma_decode
        from sdbench.contracts import validate_request

        assert os.environ["CUDA_VISIBLE_DEVICES"] == run["gpu_uuid"]
        backend = GemmaBackend(run["config"])
        proposer = backend.proposer
        diagnostic_dtype = run.get("diagnostic_dtype", "bfloat16")
        if diagnostic_dtype not in {"bfloat16", "float16"}:
            raise ValueError("diagnostic dtype must be bfloat16 or float16")
        if diagnostic_dtype != "bfloat16":
            # Stage both models on CPU to avoid overlapping old/new GPU copies.
            backend.target.to(device="cpu", dtype=getattr(torch, diagnostic_dtype))
            proposer.draft_model.to(device="cpu", dtype=getattr(torch, diagnostic_dtype))
            torch.cuda.empty_cache()
            backend.target.to(backend.device)
            proposer.draft_model.to(backend.device)
        head = backend.target.get_output_embeddings()
        phase = {"name": "ar", "prefix": [], "prompt_length": None}
        ar_predictions, events = {}, []

        def before_target(_module, _args, kwargs):
            ids = kwargs["input_ids"][0].tolist()
            positions = kwargs.get("position_ids")
            start = int(positions[0, 0]) if positions is not None else 0
            phase["prefix"] = phase["prefix"][:start] + ids
            phase["forward_start"] = start
            phase["forward_length"] = len(ids)
            if start == 0:
                phase["prompt_length"] = len(ids)

        def after_head(_module, args, _output):
            phase["hidden"] = args[0].detach().clone()

        target_hook = backend.target.register_forward_pre_hook(before_target, with_kwargs=True)
        head_hook = head.register_forward_hook(after_head)
        original_select = gemma_decode._target_tokens

        def top(logits):
            values, ids = logits.float().topk(8)
            return [{"token_id": i, "logit": v} for i, v in zip(ids.tolist(), values.tolist())]

        def project_fp32(hidden, suppress):
            # Only inspect a mismatching prediction. Chunk the large vocabulary
            # projection to avoid allocating an additional full FP32 head.
            hidden = hidden.to(device=head.weight.device, dtype=torch.float32)
            chunks = []
            for start in range(0, head.weight.shape[0], 4096):
                weight = head.weight[start:start + 4096].float()
                chunks.append(torch.nn.functional.linear(hidden, weight).cpu())
            logits = torch.cat(chunks, dim=-1)
            softcap = backend.target.config.get_text_config().final_logit_softcapping
            if softcap is not None:
                logits = (logits / softcap).tanh() * softcap
            if suppress:
                logits[suppress] = -float("inf")
            return logits

        def select(logits, suppress):
            chosen = original_select(logits, suppress)
            count = logits.shape[1]
            first_prediction = (phase["forward_start"] + phase["forward_length"]
                                - count + 1 - phase["prompt_length"])
            for row in range(count):
                index = first_prediction + row
                value = logits[0, row].detach().cpu().clone()
                if not bool(torch.isfinite(value).all()):
                    raise ValueError("nonfinite target logits in diagnostic")
                if suppress:
                    value[suppress] = -float("inf")
                hidden = phase["hidden"][0, row].detach().cpu().clone()
                if phase["name"] == "ar":
                    ar_predictions[index] = (value, hidden)
                    continue
                prefix = phase["prefix"][phase["prompt_length"]:phase["prompt_length"] + index]
                same = prefix == phase["reference"][:index]
                event = {"prediction_index": index, "same_prefix_as_ar": same,
                         "sd_token_id": int(chosen[0, row]), "sd_top": top(value)}
                if same and index in ar_predictions:
                    ar_logits, ar_hidden = ar_predictions[index]
                    event.update(ar_token_id=int(ar_logits.argmax()), ar_top=top(ar_logits),
                                 hidden_max_abs_difference=float((ar_hidden.float() - hidden.float()).abs().max()),
                                 hidden_mean_abs_difference=float((ar_hidden.float() - hidden.float()).abs().mean()))
                    if event["ar_token_id"] != event["sd_token_id"]:
                        event["ar_fp32_head_top"] = top(project_fp32(ar_hidden, suppress))
                        event["sd_fp32_head_top"] = top(project_fp32(hidden, suppress))
                events.append(event)
            return chosen

        gemma_decode._target_tokens = select
        requests = [validate_request(json.loads(line))
                    for line in (run_dir / "requests.jsonl").read_text().splitlines()]
        if len(requests) != 1 or requests[0]["generation"]["max_new_tokens"] > 32:
            raise ValueError("diagnostic requires exactly one request of at most 32 new tokens")
        request = requests[0]
        backend.proposer = None
        backend.config["method"] = "ar"
        with torch.inference_mode():
            ar_response, ar_cycles = backend.generate(request)
        phase.update(name="sd", prefix=[], reference=ar_response["output_token_ids"])
        backend.proposer = proposer
        backend.config["method"] = run["config"]["method"]
        with torch.inference_mode():
            sd_response, sd_cycles = backend.generate(request)
        for response in (ar_response, sd_response):
            response["metadata"]["comparison"]["dtype"] = diagnostic_dtype
            response["metadata"]["diagnostic_cast"] = "Loaded original BF16 checkpoint then explicit cast"
        gemma_decode._target_tokens = original_select
        head_hook.remove()
        target_hook.remove()
        record = {"request": request, "ar": {"response": ar_response, "cycles": ar_cycles},
                  "sd": {"response": sd_response, "cycles": sd_cycles}, "events": events,
                  "policy": {"dtype": diagnostic_dtype,
                             "fp32_chunked_head": "inspection only; never changes output token choices"}}
        with (results / "aligned-predictions.json").open("x") as output:
            json.dump(record, output, ensure_ascii=False, indent=2, allow_nan=False)
        mismatches = [e for e in events if "ar_token_id" in e and e["ar_token_id"] != e["sd_token_id"]]
        summary.update(exit_code=0, conclusion="diagnostics_collected_not_a_correctness_pass",
                       tokens_equal=ar_response["output_token_ids"] == sd_response["output_token_ids"],
                       aligned_mismatches=mismatches, results="results/aligned-predictions.json")
        print(json.dumps({k: v for k, v in summary.items() if k != "aligned_mismatches"}), flush=True)
    except Exception as error:
        import traceback
        summary.update(error_type=type(error).__name__, error=str(error))
        traceback.print_exc()
    summary["finished_at"] = datetime.now().astimezone().isoformat()
    signal.alarm(0)
    with (run_dir / "summary.json").open("x") as output:
        json.dump(summary, output, ensure_ascii=False, indent=2, allow_nan=False)
    return summary["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
