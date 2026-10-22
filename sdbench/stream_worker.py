"""Persistent stdin JSONL worker; machine responses go only to --output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

from .contracts import ContractError, validate_request
from .worker import _failure, build_backend, execute_requests


def serve(lines, config, output, factory=None, *, worker_session=None):
    """Consume each input line once, loading at most one backend for the stream.

    Input errors are written by the request iterator before it advances, preserving
    input order without buffering future requests or interrupting the loaded model.
    Even blank input lines receive an explicit error record.
    """
    count = failures = 0
    identifiers = set()

    def write(record):
        nonlocal count, failures
        if worker_session is not None:
            record = {**record, "worker_session": worker_session}
        # ASCII escaping preserves even invalid Unicode input as JSON evidence.
        output.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")
        output.flush()
        count += 1
        failures += record["response"]["status"] != "ok"

    def requests():
        for line_number, line in enumerate(lines, 1):
            try:
                raw = json.loads(line)
            except (ValueError, RecursionError) as error:
                record = _failure(
                    config, {"request_id": f"<invalid-line-{line_number}>",
                             "input_line": line_number, "raw_line": line.rstrip("\r\n")},
                    error, "parse")
                write(record)
                continue
            identifier = raw.get("request_id") if isinstance(raw, dict) else None
            if isinstance(identifier, str) and identifier:
                if identifier in identifiers:
                    error = ValueError(
                        f"duplicate request_id at input line {line_number}: {identifier!r}")
                    try:
                        record = _failure(config, raw, error, "duplicate_request_id")
                    except RecursionError:
                        record = _failure(config, {
                            "request_id": identifier, "input_line": line_number,
                            "raw_line": line.rstrip("\r\n"),
                        }, error, "duplicate_request_id")
                    write(record)
                    continue
                identifiers.add(identifier)
            try:
                # The common validator deep-copies JSON; extremely deep but
                # parseable input can exceed that copy's recursion limit.
                validate_request(raw)
            except ContractError:
                pass  # Ordinary request failures keep the common worker path.
            except RecursionError as error:
                evidence = {
                    "request_id": identifier if isinstance(identifier, str) and identifier
                    else f"<invalid-line-{line_number}>",
                    "input_line": line_number, "raw_line": line.rstrip("\r\n"),
                }
                write(_failure(config, evidence, error, "request"))
                continue
            yield raw

    for record in execute_requests(requests(), config, factory or build_backend):
        write(record)
    if not count:
        print("stream worker received no input requests", file=sys.stderr, flush=True)
    return int(bool(failures) or not count)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, help="New JSONL path; existing files are refused")
    parser.add_argument("--worker-session", help="Client session identifier echoed in every bundle")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        return serve(sys.stdin, config, handle, worker_session=args.worker_session)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc(file=sys.stderr)
        raise SystemExit(1)
