"""Check complete worker matrices without dropping failed or missing requests."""
from __future__ import annotations

from .compare import compare_outputs
from .contracts import ContractError, request_fingerprint, validate_request, validate_response


def compare_matrix(requests, records_by_name, references, *, worker_configs=None):
    expected = {}
    errors, comparisons, indexed = [], [], {}
    for request in requests:
        request = validate_request(request)
        identifier = request["request_id"]
        if identifier in expected:
            raise ValueError(f"duplicate input request: {identifier}")
        expected[identifier] = request
    if not expected or not records_by_name or not references:
        errors.append({"error": "requests, workers and comparisons must be nonempty"})
    for name, records in records_by_name.items():
        indexed[name] = {}
        sd_record_count, proposal_count = 0, 0
        for index, record in enumerate(records):
            try:
                response, cycles = record["response"], record["cycles"]
                identifier = response["request_id"]
                if identifier not in expected:
                    raise ValueError(f"unexpected request: {identifier}")
                if identifier in indexed[name]:
                    raise ValueError(f"duplicate request: {identifier}")
                # Keep presence separate from validity; invalid evidence cannot pass.
                indexed[name][identifier] = record
                request = expected[identifier]
                if not isinstance(cycles, list):
                    raise ValueError("cycles must be a list; absent trace cannot pass")
                if worker_configs is not None:
                    config = worker_configs[name]
                    for field, key in (("backend", "backend"), ("method", "method"), ("model", "model_id")):
                        if response[field] != config[key]:
                            raise ValueError(f"response {field} differs from planned worker")
                if request_fingerprint(response.get("request")) != request_fingerprint(request):
                    raise ValueError("worker embedded request differs from requested input")
                validate_response(response, request=request, cycles=cycles)
                if response["status"] != "ok":
                    raise ValueError("worker reported failure")
                metadata = response["metadata"]["comparison"]
                if not isinstance(metadata, dict) or not all(
                    key in metadata for key in ("resolved_generation", "target_revision")
                ):
                    raise ValueError("comparison metadata is incomplete")
                if not isinstance(metadata["target_revision"], str) or not metadata["target_revision"].strip():
                    raise ValueError("target_revision must be a nonempty string")
                resolved = validate_request({**request, "generation": metadata["resolved_generation"]})
                actual, requested = resolved["generation"], request["generation"]
                if actual["eos_token_ids"] is None:
                    raise ValueError("resolved generation must explicitly identify EOS tokens")
                for key in ("max_new_tokens", "temperature", "repetition_penalty", "repetition_stop"):
                    if actual.get(key) != requested.get(key):
                        raise ValueError(f"resolved generation changed requested {key}")
                if requested["eos_token_ids"] is not None and actual["eos_token_ids"] != requested["eos_token_ids"]:
                    raise ValueError("resolved generation changed explicitly requested EOS")
                if not set(requested["suppress_tokens"]).issubset(actual["suppress_tokens"]):
                    raise ValueError("resolved generation removed requested suppression")
                # Original request evidence was already validated above. Check
                # model-resolved stopping on a separate view without rewriting it.
                stopping_view = {key: value for key, value in response.items()
                                 if key not in {"request", "request_fingerprint", "generation"}}
                validate_response(stopping_view, request=resolved, cycles=cycles)
                if set(response["output_token_ids"]) & set(actual["suppress_tokens"]):
                    raise ValueError("output contains suppressed tokens")
                if response["method"] in {"vispec", "hivis", "eagle3", "dflash", "msd", "msd_vskip"}:
                    sd_record_count += 1
                    request_proposals = sum(cycle["proposal_count"] for cycle in cycles)
                    proposal_count += request_proposals
                    if len(response["output_token_ids"]) > 1 and not request_proposals:
                        raise ValueError("multi-token SD request has no actual proposal evidence")
            except (ContractError, ValueError, KeyError, TypeError) as error:
                errors.append({"worker": name, "record_index": index, "error": str(error)})
        missing = sorted(set(expected) - set(indexed[name]))
        if missing:
            errors.append({"worker": name, "error": "missing requests", "request_ids": missing})
        if sd_record_count and not proposal_count:
            errors.append({"worker": name, "error": "SD smoke has no actual proposal evidence"})
    for candidate, reference in references.items():
        if candidate == reference or candidate not in indexed or reference not in indexed:
            errors.append({"worker": candidate, "error": f"invalid reference: {reference}"})
            continue
        for identifier in expected:
            left = indexed[reference].get(identifier)
            right = indexed[candidate].get(identifier)
            if left is None or right is None:
                continue
            left, right = left["response"], right["response"]
            def metadata(response):
                value = response.get("metadata")
                return value.get("comparison") if isinstance(value, dict) else None
            result = compare_outputs(
                left, right,
                reference_metadata=metadata(left),
                candidate_metadata=metadata(right),
            )
            comparisons.append({"reference": reference, "candidate": candidate, **result})
    return {
        "passed": not errors and bool(comparisons) and all(c["matched"] for c in comparisons),
        "request_count": len(expected), "worker_count": len(records_by_name),
        "comparisons": comparisons, "errors": errors,
    }
