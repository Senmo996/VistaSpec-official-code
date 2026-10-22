"""Strict output comparison that records failures without repairing output."""
from __future__ import annotations

from itertools import zip_longest
from typing import Any, Mapping

from .contracts import ContractError, _json_equal, _object, validate_request, validate_response


def compare_outputs(
    reference: Mapping[str, Any], candidate: Mapping[str, Any], *,
    reference_request: Mapping[str, Any] | None = None,
    candidate_request: Mapping[str, Any] | None = None,
    reference_metadata: Mapping[str, Any] | None = None,
    candidate_metadata: Mapping[str, Any] | None = None,
) -> dict:
    """Compare raw token IDs and stopping while requiring equivalent input conditions.

    Full requests can be passed explicitly or embedded in response["request"].
    Arbitrary execution metadata (e.g. dtype/model revision/template digest) is
    compared exactly if provided. Backend and method intentionally may differ.
    Invalid responses return diagnostics; they can never be reported as matched.
    """
    errors = []
    mismatches = []
    normalized_requests = []

    def checked_object(value: Any, side: str, name: str) -> dict:
        try:
            return _object(value, name)
        except ContractError as error:
            errors.append({"side": side, "error": str(error)})
            return {}

    reference = checked_object(reference, "reference", "response")
    candidate = checked_object(candidate, "candidate", "response")
    for label, output, supplied in (
        ("reference", reference, reference_request),
        ("candidate", candidate, candidate_request),
    ):
        raw = supplied if supplied is not None else output.get("request")
        normalized = None
        if raw is None:
            errors.append({"side": label, "error": "request evidence missing"})
        else:
            try:
                normalized = validate_request(raw)
            except ContractError as error:
                errors.append({"side": label, "error": str(error)})
        normalized_requests.append(normalized)
        try:
            validate_response(output, request=normalized)
        except ContractError as error:
            errors.append({"side": label, "error": str(error)})
        if output.get("status") == "error":
            errors.append({"side": label, "error": "backend reported failure"})

    def difference(field: str, left: Any, right: Any) -> None:
        if not _json_equal(left, right):
            mismatches.append({"field": field, "reference": left, "candidate": right})

    def mapping_differences(prefix: str, left: dict, right: dict) -> None:
        for field in sorted(set(left) | set(right)):
            if (field in left) != (field in right):
                mismatches.append({
                    "field": f"{prefix}.{field}", "reference": left.get(field),
                    "candidate": right.get(field), "reference_present": field in left,
                    "candidate_present": field in right,
                })
            else:
                difference(f"{prefix}.{field}", left[field], right[field])

    for field in ("request_id", "model"):
        difference(field, reference.get(field), candidate.get(field))
    left_request, right_request = normalized_requests
    if left_request is not None and right_request is not None:
        mapping_differences("request", left_request, right_request)
    if reference_metadata is not None or candidate_metadata is not None:
        left_metadata = checked_object(
            {} if reference_metadata is None else reference_metadata, "reference", "metadata")
        right_metadata = checked_object(
            {} if candidate_metadata is None else candidate_metadata, "candidate", "metadata")
        mapping_differences("metadata", left_metadata, right_metadata)
    left = reference.get("output_token_ids", [])
    right = candidate.get("output_token_ids", [])
    first_difference = None
    if isinstance(left, list) and isinstance(right, list):
        for index, (left_token, right_token) in enumerate(zip_longest(left, right)):
            if left_token != right_token:
                first_difference = {
                    "index": index, "reference_token_id": left_token,
                    "candidate_token_id": right_token}
                break
    else:
        errors.append({"side": "comparison", "error": "token IDs must be lists"})
    tokens_matched = isinstance(left, list) and isinstance(right, list) and left == right
    stop_matched = reference.get("stop_reason") == candidate.get("stop_reason")
    comparable = not errors and not mismatches
    return {
        "request_id": reference.get("request_id"),
        "comparable": comparable,
        "matched": comparable and tokens_matched and stop_matched,
        "tokens_matched": tokens_matched,
        "stop_reason_matched": stop_matched,
        "text_matched": reference.get("output_text") == candidate.get("output_text"),
        "reference_token_count": len(left) if isinstance(left, list) else None,
        "candidate_token_count": len(right) if isinstance(right, list) else None,
        "first_difference": first_difference,
        "condition_mismatches": mismatches,
        "validation_errors": errors,
    }
