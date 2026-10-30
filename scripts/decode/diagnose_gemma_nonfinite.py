#!/usr/bin/env python3
"""Locate the first nonfinite Gemma module output for one archived image request."""
import json
import os
from pathlib import Path
import signal
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(run_dir):
    directory = Path(run_dir)
    run = json.loads((directory / "run.json").read_text())
    summary = {"run_tag": run["run_tag"], "run_type": "debug", "exit_code": 1,
               "log": run["log"], "status_file": run["status_file"]}
    evidence = {"first_nonfinite_module": None, "nonfinite_parameters": []}

    def deadline(_signum, _frame):
        raise TimeoutError("diagnostic deadline or termination")

    signal.signal(signal.SIGALRM, deadline)
    signal.signal(signal.SIGTERM, deadline)
    signal.alarm(run["budget"]["total_seconds"])
    try:
        from scripts.decode.run_decode_matrix import wait_gpu
        with (ROOT / run["wait_log"]).open("x") as output:
            wait_gpu(run["gpu_uuid"], 35000, 60, output)
        import torch
        from sdbench.backends.gemma import GemmaBackend
        from sdbench.contracts import validate_request
        assert os.environ["CUDA_VISIBLE_DEVICES"] == run["gpu_uuid"]
        backend = GemmaBackend(run["config"])
        if run.get("diagnostic_text_dtype") == "float16":
            # Keep the original BF16 vision projector; cast only text weights.
            backend.target.model.language_model.to(dtype=torch.float16)
            backend.target.lm_head.to(dtype=torch.float16)
        evidence["actual_precision"] = {
            "text": str(backend.target.model.language_model.embed_tokens.weight.dtype),
            "vision": str(backend.target.model.embed_vision.patch_dense.weight.dtype),
        }

        def tensor_stats(value):
            finite = torch.isfinite(value)
            values = value[finite]
            return {"shape": list(value.shape), "dtype": str(value.dtype),
                    "nan": int(torch.isnan(value).sum()),
                    "positive_inf": int(torch.isposinf(value).sum()),
                    "negative_inf": int(torch.isneginf(value).sum()),
                    "finite_abs_max": float(values.abs().max()) if values.numel() else None}

        for name, parameter in backend.target.named_parameters():
            if not bool(torch.isfinite(parameter).all()):
                evidence["nonfinite_parameters"].append({"name": name, **tensor_stats(parameter)})

        def tensors(value):
            if isinstance(value, torch.Tensor):
                return [value]
            if isinstance(value, (list, tuple)):
                return [tensor for item in value for tensor in tensors(item)]
            return []

        def inspect(name):
            def hook(_module, args, output):
                values = tensors(output)
                bad = [value for value in values if not bool(torch.isfinite(value).all())]
                if bad:
                    evidence["first_nonfinite_module"] = {
                        "name": name, "type": type(_module).__name__,
                        "inputs": [tensor_stats(value) for value in tensors(args)],
                        "outputs": [tensor_stats(value) for value in bad],
                    }
                    raise FloatingPointError(f"first nonfinite module: {name}")
            return hook

        handles = [module.register_forward_hook(inspect(name))
                   for name, module in backend.target.named_modules()]
        request = validate_request(json.loads((directory / "request.json").read_text()))
        if request["generation"]["max_new_tokens"] != 1:
            raise ValueError("diagnostic budget is one generated token")
        try:
            with torch.inference_mode():
                response, cycles = backend.generate(request)
            evidence["finite_output_token_ids"] = response["output_token_ids"]
        except Exception as error:
            evidence["generation_error"] = {"type": type(error).__name__, "message": str(error)}
            if evidence["first_nonfinite_module"] is None:
                raise
        finally:
            for handle in handles:
                handle.remove()
        summary.update(exit_code=0, conclusion=("nonfinite_diagnostic_collected_not_decode_success"
                       if evidence["first_nonfinite_module"] else "finite_prefill_only_not_full_decode_pass"),
                       evidence=evidence)
    except Exception as error:
        import traceback
        summary.update(error_type=type(error).__name__, error=str(error), evidence=evidence)
        traceback.print_exc()
    summary["finished_at"] = datetime.now().astimezone().isoformat()
    signal.alarm(0)
    with (directory / "summary.json").open("x") as output:
        json.dump(summary, output, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary), flush=True)
    return summary["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
