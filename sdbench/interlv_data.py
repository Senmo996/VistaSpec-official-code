"""Offline InterLV Level2 split, private preparation and complete KB asset gate.

No question, answer, entity identifier or source image filename is included in
public metadata or exception messages. Passing the asset gate establishes only
local image availability, never readiness of the retrieval/model pipeline.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
from pathlib import Path, PurePosixPath
import warnings
from urllib.parse import urlsplit


UPSTREAM_REVISION = "307187ff12ce86c2329c81708424f80abf850d14"
LEVEL2_SHA256 = "54b43ba5f0ea6b7dfd350c0f7f10ca499ba9c4fed2344e4a6cf10b4da7932c0b"
KB_SHA256 = "812850e67e2a93aecb8e526129524baf66747a831406dd933e705efac54031e5"
LEVEL2_ORIGINAL_SHA256 = "fa14e11e0effc1280a995e3b8bac7df8e71f7564fa99274ca276f5b441f523e2"
SPLIT_NAMESPACE = "interlv-level2-dev-v1:"
MISSING_IMAGE_QID = "Q5628230"
QUESTION_FILTER_METHOD = "target-qid-or-exact-question-reference-v1"


class InterLVDataError(ValueError):
    """A metadata-only validation error; source values must never be echoed."""


class AssetReadinessError(InterLVDataError):
    """Local assets are incomplete; index construction must stop."""


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def validate_level2(rows):
    """Validate the exact decrypted schema without including row values in errors."""
    if not isinstance(rows, list) or not rows:
        raise InterLVDataError("Level2 must be a nonempty list")
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {"id", "question", "answer", "entity_qid"}:
            raise InterLVDataError(f"Level2 row {index}: unexpected schema")
        if type(row["id"]) is not int:
            raise InterLVDataError(f"Level2 row {index}: id must be an integer")
        if row["id"] in seen:
            raise InterLVDataError(f"Level2 row {index}: duplicate id")
        seen.add(row["id"])
        for key in ("question", "answer", "entity_qid"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise InterLVDataError(f"Level2 row {index}: {key} must be a nonempty string")
    return rows


def select_split(rows):
    """Reserve exactly one development ID using only a fixed hash of each ID."""
    validate_level2(rows)
    ids = sorted(row["id"] for row in rows)
    dev_id = min(ids, key=lambda item: (_digest((SPLIT_NAMESPACE + str(item)).encode()), item))
    return {"dev_ids": [dev_id], "holdout_ids": [item for item in ids if item != dev_id]}


def _safe_reference(value, index):
    if not isinstance(value, str) or not value.strip():
        raise InterLVDataError(f"KB row {index}: image reference must be a nonempty string")
    # Upstream uses relative data/image/<basename>. Never honor source absolute
    # paths, URLs, backslashes, traversal, or query/fragment decorations.
    parsed = urlsplit(value)
    parts = PurePosixPath(value).parts
    if (parsed.scheme or parsed.netloc or parsed.query or parsed.fragment
            or value.startswith("/") or "\\" in value or "\x00" in value
            or ".." in parts or not parts or parts[-1] in (".", "..")):
        raise InterLVDataError(f"KB row {index}: unsafe image reference")
    return PurePosixPath(value)


def audit_assets(kb_rows, *, image_root=None):
    """Audit every KB row against an explicit local basename directory.

    Rows with no original image are counted separately. Every declared image
    must decode successfully for ready_for_index; no placeholder is synthesized.
    The returned report contains counts, row offsets and verified content hashes.
    """
    from PIL import Image, UnidentifiedImageError

    if not isinstance(kb_rows, list) or not kb_rows:
        raise InterLVDataError("KB must be a nonempty list")
    root = Path(image_root).resolve() if image_root is not None else None
    if root is not None and root.exists() and not root.is_dir():
        raise InterLVDataError("image_root must be a local directory")
    report = {"kb_rows": len(kb_rows), "declared_images": 0, "original_blank": 0,
              "present": 0, "missing": 0, "corrupt": 0, "verified_images": []}
    ids, mappings = set(), {}
    for index, row in enumerate(kb_rows):
        allowed = {"id", "qid", "text", "image_path", "local_image_path"}
        if (not isinstance(row, dict) or not {"id", "qid", "text", "local_image_path"} <= set(row)
                or not set(row) <= allowed):
            raise InterLVDataError(f"KB row {index}: unexpected schema")
        for key in ("id", "qid", "text"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise InterLVDataError(f"KB row {index}: {key} must be a nonempty string")
        if row["id"] in ids:
            raise InterLVDataError(f"KB row {index}: duplicate id")
        ids.add(row["id"])
        original, local = row.get("image_path"), row["local_image_path"]
        if original in (None, "") and local in (None, ""):
            report["original_blank"] += 1
            continue
        original = _safe_reference(original, index)
        local = _safe_reference(local, index)
        if original.name != local.name:
            raise InterLVDataError(f"KB row {index}: image basename mapping conflict")
        previous = mappings.get(original.name)
        mapping = (str(original), str(local))
        if previous is not None and previous != mapping:
            raise InterLVDataError(f"KB row {index}: duplicate basename mapping conflict")
        mappings[original.name] = mapping
        report["declared_images"] += 1
        if root is None:
            report["missing"] += 1
            continue
        candidate = (root / original.name).resolve()
        if not candidate.is_relative_to(root):
            raise InterLVDataError(f"KB row {index}: image resolves outside image_root")
        if not candidate.is_file():
            report["missing"] += 1
            continue
        try:
            payload = candidate.read_bytes()
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(payload)) as image:
                    image.verify()
                # verify() checks container structure; load() also checks pixels.
                with Image.open(io.BytesIO(payload)) as image:
                    image.load()
        except (OSError, ValueError, SyntaxError, UnidentifiedImageError,
                Image.DecompressionBombError, Image.DecompressionBombWarning):
            report["corrupt"] += 1
            continue
        report["present"] += 1
        report["verified_images"].append({"row_index": index, "sha256": _digest(payload)})
    report["ready_for_index"] = (report["declared_images"] > 0
                                 and report["present"] == report["declared_images"])
    return report


def validate_assets(kb_rows, *, image_root=None, excluded_missing_qids=()):
    """Strict by default; explicit exclusions preserve raw missing-image counts."""
    if (not isinstance(excluded_missing_qids, (list, tuple))
            or any(not isinstance(qid, str) or not qid for qid in excluded_missing_qids)
            or len(set(excluded_missing_qids)) != len(excluded_missing_qids)):
        raise InterLVDataError("invalid excluded-image identifiers")
    report = audit_assets(kb_rows, image_root=image_root)
    if excluded_missing_qids:
        if image_root is None:
            raise AssetReadinessError("explicit image root required for exclusions")
        root = Path(image_root).resolve()
        excluded = []
        for qid in excluded_missing_qids:
            matches = [(i, row) for i, row in enumerate(kb_rows) if row['qid'] == qid]
            if len(matches) != 1:
                raise AssetReadinessError("excluded image must identify exactly one KB row")
            index, row = matches[0]
            reference = _safe_reference(row.get('local_image_path'), index)
            candidate = root / reference.name
            if candidate.exists() or candidate.is_symlink():
                raise AssetReadinessError("only absent images may be explicitly excluded")
            excluded.append({'row_index': index, 'qid': qid})
        report['excluded_missing_images'] = sorted(excluded, key=lambda item: item['row_index'])
        report['ready_for_subset_index'] = (report['missing'] == len(excluded)
                                           and report['corrupt'] == 0 and report['present'] > 0)
        if report['ready_for_subset_index']:
            return report
    if not report["ready_for_index"]:
        raise AssetReadinessError(
            "local image assets not ready: "
            f"declared={report['declared_images']}, missing={report['missing']}, corrupt={report['corrupt']}")
    return report


def missing_image_question_filter(rows):
    """Use only declared target IDs and exact question references, never answers.

    This cannot establish all indirect dependencies: runtime text hits on the
    missing entity must terminate the trajectory as a resource exclusion.
    """
    validate_level2(rows)
    reference = re.compile(r'(?i)\bQ5628230\b|\bFowler[\s_]+Mear\b')
    eligible, excluded = [], []
    for row in sorted(rows, key=lambda item: item['id']):
        reasons = []
        if row['entity_qid'].strip() == MISSING_IMAGE_QID:
            reasons.append('annotated_entity_qid')
        if reference.search(row['question'].replace('_', ' ')):
            reasons.append('question_entity_reference')
        if reasons:
            excluded.append({'id': row['id'], 'reasons': reasons})
        else:
            eligible.append(row['id'])
    return {'method': QUESTION_FILTER_METHOD, 'total': len(rows),
            'eligible_ids': eligible, 'excluded': excluded,
            'indirect_dependencies_complete': False,
            'runtime_rule': 'terminate_on_excluded_entity_text_hit'}


def validate_image_exclusion_policy(policy, *, development_id=None):
    """Real entry points allow only the one user-authorized, frozen source gap."""
    if (not isinstance(policy, dict) or set(policy) != {'schema_version', 'excluded_missing_qids',
            'kb_sha256', 'level2_original_sha256', 'question_filter'}
            or type(policy.get('schema_version')) is not int or policy['schema_version'] != 1
            or policy.get('excluded_missing_qids') != [MISSING_IMAGE_QID]
            or policy.get('kb_sha256') != KB_SHA256
            or policy.get('level2_original_sha256') != LEVEL2_ORIGINAL_SHA256):
        raise InterLVDataError('unsupported image exclusion policy or source')
    report = policy['question_filter']
    if (not isinstance(report, dict) or set(report) != {'method', 'total', 'eligible_ids', 'excluded',
            'indirect_dependencies_complete', 'runtime_rule'}
            or report.get('method') != QUESTION_FILTER_METHOD or report.get('total') != 225
            or report.get('indirect_dependencies_complete') is not False
            or report.get('runtime_rule') != 'terminate_on_excluded_entity_text_hit'
            or not isinstance(report.get('eligible_ids'), list) or not isinstance(report.get('excluded'), list)):
        raise InterLVDataError('invalid question exclusion record')
    eligible, excluded = report['eligible_ids'], report['excluded']
    if any(not isinstance(item, dict) or set(item) != {'id', 'reasons'}
           or not isinstance(item['reasons'], list) or not item['reasons']
           or any(reason not in ('annotated_entity_qid', 'question_entity_reference') for reason in item['reasons'])
           for item in excluded):
        raise InterLVDataError('invalid question exclusion reasons')
    ids = eligible + [item['id'] for item in excluded]
    if (any(type(item) is not int for item in ids) or sorted(ids) != list(range(1, 226))
            or eligible != sorted(eligible)
            or (development_id is not None and development_id not in eligible)):
        raise InterLVDataError('question eligibility differs or development task is excluded')
    return list(policy['excluded_missing_qids'])


def _exclusive_write(path, payload, mode):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2) + "\n").encode()


def prepare_level2(raw_payload, kb_rows, output_dir, *, image_root=None,
                   input_hashes=None):
    """Create a new version directory, private raw/input/scoring files and metadata.

    The API accepts synthetic bytes for tests. The CLI alone loads real data and
    enforces pinned source hashes, upstream revision and the 225-row contract.
    Existing output directories (even empty ones) are never reused or overwritten.
    """
    try:
        rows = json.loads(raw_payload)
    except (ValueError, UnicodeError, TypeError):
        raise InterLVDataError("decrypted Level2 payload is not valid JSON") from None
    validate_level2(rows)
    split = select_split(rows)
    audit = audit_assets(kb_rows, image_root=image_root)
    destination = Path(output_dir)
    destination.mkdir(mode=0o755, parents=True, exist_ok=False)
    private = destination / "private"
    private.mkdir(mode=0o700)
    dev = set(split["dev_ids"])
    dev_inputs = [{"id": row["id"], "question": row["question"]}
                  for row in sorted(rows, key=lambda row: row["id"]) if row["id"] in dev]
    scoring = [{key: row[key] for key in ("id", "answer", "entity_qid")}
               for row in sorted(rows, key=lambda row: row["id"])]
    def jsonl(items):
        return b"".join((json.dumps(item, ensure_ascii=True, sort_keys=True) + "\n").encode()
                        for item in items)
    outputs = {}
    for name, payload in (("level2.original.json", raw_payload),
                          ("dev_inputs.jsonl", jsonl(dev_inputs)),
                          ("scoring.jsonl", jsonl(scoring))):
        _exclusive_write(private / name, payload, 0o600)
        outputs[name] = {"sha256": _digest(payload)}
    manifest = {"schema_version": 1, "upstream_revision": UPSTREAM_REVISION,
                "status": "prepared", "counts": {"level2": len(rows), "dev": len(dev_inputs),
                                                    "holdout": len(split["holdout_ids"])},
                "split": split, "inputs": dict(input_hashes or {}), "outputs": outputs,
                "schemas": {"raw": ["id", "question", "answer", "entity_qid"],
                            "dev_inputs": ["id", "question"],
                            "scoring": ["id", "answer", "entity_qid"]},
                "config": {"split_namespace": SPLIT_NAMESPACE, "image_mapping": "explicit-root-basename",
                           "image_root_provided": image_root is not None, "network_allowed": False},
                "assets": audit, "ready_for_index": audit["ready_for_index"],
                "full_pipeline_ready": False}
    _exclusive_write(destination / "manifest.json", _json_bytes(manifest), 0o644)
    return manifest
