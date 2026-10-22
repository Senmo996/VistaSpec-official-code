"""CPU-only initial requests. Evaluation data never crosses this allowlist.

MMBC numeric modality names remain provisional: upstream publishes the labels
but does not explicitly document the numeric mapping in its README or evaluator.
Screening is therefore not a frozen or manually reviewed evaluation subset.
"""
from __future__ import annotations

import base64
import binascii
from collections import Counter
import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import unquote, urlsplit

from .contracts import validate_request


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _id(value: Any) -> str:
    if type(value) is int and value >= 0:
        return str(value)
    return _text(value, "task ID")


def select_tasks(rows: Iterable[Mapping], task_ids: Iterable[str], *,
                 id_field: str) -> list[Mapping]:
    """Select explicit IDs in requested order; missing/duplicate IDs are errors."""
    requested = [_id(item) for item in task_ids]
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("requested task IDs must be nonempty and unique")
    indexed = {}
    for row in rows:
        task_id = _id(row.get(id_field))
        if task_id in indexed:
            raise ValueError("duplicate task ID in dataset")
        indexed[task_id] = row
    if set(requested) - indexed.keys():
        raise ValueError("requested task IDs are missing from dataset")
    return [indexed[task_id] for task_id in requested]


def _request(benchmark: str, task_id: str, content: Any, max_new_tokens: int) -> dict:
    return validate_request({
        "request_id": f"{benchmark}:{task_id}:0",
        "benchmark": benchmark, "task_id": task_id, "turn_id": 0,
        "messages": [{"role": "user", "content": content}],
        "generation": {"max_new_tokens": max_new_tokens},
    })


def build_swe_request(row: Mapping, *, split: str,
                      dev_task_ids: Iterable[str], max_new_tokens: int = 128) -> dict:
    """Build a dev-only issue request using IDs from the locked dev manifest.

    Repository/base_commit are infrastructure metadata, not model observations.
    The caller must source dev_task_ids from the pinned dev manifest.
    """
    task_id = _id(row.get("instance_id"))
    if split != "dev" or row.get("split", "dev") != "dev":
        raise ValueError("engineering request builder accepts SWE dev only")
    if task_id not in set(dev_task_ids):
        raise ValueError("task is outside the locked SWE dev boundary")
    return _request("swe-bench-lite-dev", task_id,
                    _text(row.get("problem_statement"), "problem_statement"),
                    max_new_tokens)


def _mmbc_question(row: Mapping) -> str:
    # Same XOR/SHA-256 algorithm as upstream src/decrypt.py, applied ONLY to the
    # public question. Never copy/decrypt answer, checklist, source, or canary.
    try:
        encrypted = base64.b64decode(_text(row.get("question"), "question"), validate=True)
        key = hashlib.sha256(_text(row.get("canary"), "decryption key").encode()).digest()
        question = bytes(c ^ key[i % len(key)] for i, c in enumerate(encrypted)).decode()
        return _text(question, "decoded question")
    except (ValueError, UnicodeError, binascii.Error):
        raise ValueError("MMBC question decryption failed") from None


def _original_image(url: Any, repository_root: Path) -> str:
    """Resolve only the official original attachment namespace, with no fetch."""
    parsed = urlsplit(_text(url, "original image URL"))
    prefix = "/MMBrowseComp/MM-BrowseComp/refs/heads/main/MMBC_images/"
    path = unquote(parsed.path)
    if (parsed.scheme != "https" or parsed.netloc != "raw.githubusercontent.com"
            or parsed.query or parsed.fragment or not path.startswith(prefix)):
        raise ValueError("image is not an official original MMBC attachment")
    filename = path[len(prefix):]
    if not filename or "/" in filename or "\\" in filename or filename in {".", ".."}:
        raise ValueError("invalid MMBC attachment path")
    image_root = (repository_root / "MMBC_images").resolve()
    image = (image_root / filename).resolve()
    if image.parent != image_root or not image.is_file():
        raise ValueError("original MMBC image is missing or escapes image directory")
    return str(image)


def build_mmbrowsecomp_request(row: Mapping, *, repository_root: str | Path,
                              max_new_tokens: int = 128) -> dict:
    """Decrypt only the public question and bind original images to local files."""
    task_id = _id(row.get("id"))
    images = row.get("images")
    if not isinstance(images, list):
        raise ValueError("images must be a list (possibly empty)")
    content = [{"type": "text", "text": _mmbc_question(row)}]
    content.extend({"type": "image", "path": _original_image(url, Path(repository_root))}
                   for url in images)
    return _request("mmbrowsecomp-candidate", task_id, content, max_new_tokens)


def screen_mmbrowsecomp(rows: Iterable[Mapping]) -> dict:
    """Metadata-only provisional v0.1 filter; invalid rows are never candidates."""
    records = []
    seen = set()
    for row in rows:
        task_id = _id(row.get("id"))
        if task_id in seen:
            raise ValueError("duplicate MMBC task ID")
        seen.add(task_id)
        record = {
            "task_id": task_id, "rule_version": "v0.1",
            "category": row.get("category"), "subtask": row.get("subtask"),
            "level": row.get("level"), "split": "unassigned",
            "external_image_review": "pending", "independent_image_acquisitions": None,
            "source_availability": "not_checked", "source_checked_at": None,
            "mapping_status": "unconfirmed",
        }
        raw = row.get("checklist_property")
        labels = [part.strip() for part in raw.split(",")] if isinstance(raw, str) else []
        checklist = row.get("checklist")
        if (not labels or any(label not in {"0", "1", "2"} for label in labels)
                or not isinstance(checklist, list) or len(labels) != len(checklist)):
            record.update(status="invalid", reasons=["invalid_or_misaligned_labels"])
        else:
            counts = Counter(labels)
            image_ratio = counts["1"] / len(labels)
            reasons = []
            if counts["1"] < 2:
                reasons.append("fewer_than_two_image_items")
            if image_ratio < 0.6:
                reasons.append("image_ratio_below_0.6")
            if counts["2"]:
                reasons.append("video_item_present")
            record.update(
                status="excluded" if reasons else "candidate",
                reasons=reasons, checklist_count=len(labels),
                text_item_count=counts["0"], image_item_count=counts["1"],
                video_item_count=counts["2"], image_ratio=image_ratio)
        records.append(record)
    candidates = [record for record in records if record["status"] == "candidate"]
    return {
        "records": records, "candidates": candidates,
        "statistics": {
            "rule_version": "v0.1", "input_count": len(records),
            "candidate_count": len(candidates),
            "excluded_count": sum(r["status"] == "excluded" for r in records),
            "invalid_count": sum(r["status"] == "invalid" for r in records),
            "mapping": {"0": "text", "1": "image", "2": "video"},
            "mapping_status": "unconfirmed",
            "subset_status": "provisional_candidates_not_formal",
            "candidate_categories": dict(Counter(r["category"] for r in candidates)),
            "input_categories": dict(Counter(r["category"] for r in records)),
            "candidate_levels": dict(Counter(str(r["level"]) for r in candidates)),
            "reason_counts": dict(Counter(x for r in records for x in r["reasons"])),
            "manual_external_image_reviews_completed": 0,
        },
    }
