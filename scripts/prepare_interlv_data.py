#!/usr/bin/env python3
"""Prepare pinned InterLV Level2 privately, without network or model calls."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sdbench.interlv_data import (InterLVDataError, KB_SHA256, LEVEL2_SHA256,
                                  UPSTREAM_REVISION, prepare_level2,
                                  validate_level2)


def _decrypt_payload(payload):
    """Read the pinned upstream crypto_tool AES-256-GCM v1 wire format locally.

    Uses the public upstream test123 password, the same PBKDF2-SHA256 parameters
    and AEAD authentication as crypto_tool.decrypt_data. No upstream module is
    executed, and no decrypted bytes are ever printed.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

    if len(payload) < 49 or payload[:5] != b"ILVD\x01":
        raise InterLVDataError("unsupported encrypted payload format")
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=payload[5:21],
                     iterations=390000).derive(b"test123")
    try:
        return AESGCM(key).decrypt(payload[21:33], payload[33:], None)
    except Exception:
        raise InterLVDataError("Level2 decryption authentication failed") from None


def prepare_from_source(source_root, output_dir, *, image_root=None):
    """Enforce the real source revision, encrypted/KB hashes and Level2 row count."""
    source = Path(source_root).resolve()
    revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10, check=False)
    if revision.returncode or revision.stdout.strip() != UPSTREAM_REVISION:
        raise InterLVDataError("upstream revision mismatch")
    encrypted = (source / "data" / "level2.json.enc").read_bytes()
    kb_bytes = (source / "data" / "interlv_search_kgdb.jsonl").read_bytes()
    enc_hash, kb_hash = (hashlib.sha256(payload).hexdigest() for payload in (encrypted, kb_bytes))
    if enc_hash != LEVEL2_SHA256 or kb_hash != KB_SHA256:
        raise InterLVDataError("pinned input hash mismatch")
    raw = _decrypt_payload(encrypted)
    try:
        rows = json.loads(raw)
        kb_rows = [json.loads(line) for line in kb_bytes.split(b"\n") if line.strip()]
    except (ValueError, UnicodeError):
        raise InterLVDataError("invalid pinned source JSON") from None
    validate_level2(rows)
    if len(rows) != 225:
        raise InterLVDataError("Level2 expected exactly 225 rows")
    return prepare_level2(raw, kb_rows, output_dir, image_root=image_root,
                          input_hashes={"level2_encrypted_sha256": enc_hash, "kb_sha256": kb_hash})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new version directory; existing directories are refused")
    parser.add_argument("--image-root", type=Path,
                        help="explicit local directory containing original image basenames")
    args = parser.parse_args(argv)
    try:
        manifest = prepare_from_source(args.source_root, args.output_dir, image_root=args.image_root)
    except Exception as error:
        # Third party parsing/I/O/crypto exceptions can embed source data or local
        # filenames. Reporting only the class also keeps failed CLI logs private.
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}), file=sys.stderr)
        return 1
    summary = {"status": manifest["status"], "upstream_revision": manifest["upstream_revision"],
               "counts": manifest["counts"],
               "assets": {key: value for key, value in manifest["assets"].items()
                          if key != "verified_images"},
               "ready_for_index": manifest["ready_for_index"], "full_pipeline_ready": False}
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
