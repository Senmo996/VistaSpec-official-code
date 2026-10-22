"""Trace statistics with explicit acceptance denominators and timing coverage."""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from .contracts import ContractError, _seconds, validate_cycle


def summarize_cycles(cycles: Iterable[Mapping[str, Any]]) -> dict:
    """Recompute statistics; missing measurements and zero denominators yield None."""
    records = [validate_cycle(cycle) for cycle in cycles]
    for index, record in enumerate(records):
        if record["cycle_index"] != index:
            raise ContractError("cycle_index must start at zero and increase contiguously")
    verification = [cycle for cycle in records if cycle["proposal_count"] > 0]
    tree = [cycle for cycle in verification if cycle["proposal_kind"] == "tree"]
    proposals = sum(cycle["proposal_count"] for cycle in records)
    path_count = sum(len(cycle["proposed_token_ids"]) for cycle in records)
    verified = sum(cycle["accepted_verified"] for cycle in records)
    accepted = sum(cycle["accepted_committed"] for cycle in records)
    committed = sum(len(cycle["committed_token_ids"]) for cycle in records)
    tree_proposals = sum(cycle["proposal_count"] for cycle in tree)
    result = {
        "cycle_count": len(records), "verification_cycle_count": len(verification),
        "proposal_count": proposals, "proposed_path_token_count": path_count,
        "accepted_verified": verified, "accepted_committed": accepted,
        "committed_token_count": committed,
        "acceptance_rate": accepted / path_count if path_count else None,
        "verified_acceptance_rate": verified / path_count if path_count else None,
        "mean_accepted_length": accepted / len(verification) if verification else None,
        "mean_committed_length": committed / len(records) if records else None,
        "tree_proposal_count": tree_proposals,
        "tree_node_utilization": (
            sum(cycle["accepted_committed"] for cycle in tree) / tree_proposals
            if tree_proposals else None),
        "verified_tree_node_utilization": (
            sum(cycle["accepted_verified"] for cycle in tree) / tree_proposals
            if tree_proposals else None),
        "timing_observations": {},
    }
    for name in ("draft_seconds", "verify_seconds", "total_seconds"):
        measured = [cycle[name] for cycle in records if cycle[name] is not None]
        result["timing_observations"][name] = len(measured)
        result[name] = None
        if records and len(measured) == len(records):
            try:
                # Python 3.12 changed float sum(). Workers and the runner may
                # use different Python versions, so select one stable algorithm.
                total = math.fsum(measured)
            except OverflowError as error:
                raise ContractError(f"aggregate {name} exceeds finite timing range") from error
            result[name] = _seconds(total, f"aggregate {name}")
    return result
