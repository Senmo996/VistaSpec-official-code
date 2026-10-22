"""Bounded static web observations with original, private per-call evidence.

The child owns DNS, HTTP, HTML and Pillow work. URL checks are pragmatic guards,
not a network sandbox: urllib honors existing proxies and may resolve again.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit, urlunsplit
import uuid


ROOT = Path(__file__).resolve().parents[1]
MIN_CALL_SECONDS = 0.1


def validate_url(url):
    """Reject local URLs without DNS; the child validates every resolved IP."""
    if (not isinstance(url, str) or not url or len(url) > 8192
            or "\\" in url or any(ord(char) <= 32 or ord(char) == 127 for char in url)):
        raise ValueError("URL must be a bounded HTTP(S) string without controls")
    parts = urlsplit(url)
    if (parts.scheme not in {"http", "https"} or not parts.hostname
            or parts.username is not None or parts.password is not None):
        raise ValueError("URL requires HTTP(S), a public host and no credentials")
    host = parts.hostname.rstrip(".").lower()
    # Accessing port also rejects malformed and out-of-range port numbers.
    port = parts.port
    if port == 0 or host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("local URL is not allowed")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if "." not in host:
            raise ValueError("URL requires a public host") from None
    else:
        if not address.is_global:
            raise ValueError("nonpublic IP is not allowed")
    return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", parts.query, ""))


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _private_file(path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


def _proxy_dns_hosts(hosts):
    if not isinstance(hosts, (list, tuple)):
        raise ValueError("proxy_dns_hosts must be a list or tuple of exact DNS hosts")
    label = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    for host in hosts:
        if (not isinstance(host, str) or len(host) > 253
                or not re.fullmatch(label + r"(?:\." + label + r")+", host)
                or not host.rsplit(".", 1)[1][0].isalpha()
                or host.endswith((".lan", ".home", ".home.arpa", ".localdomain"))):
            raise ValueError("proxy DNS hosts must be exact lowercase public DNS names")
        validate_url("https://" + host + "/")
    return tuple(sorted(set(hosts)))


class WebTools:
    """Callable ``(action, remaining_seconds)`` for ``sdbench.agent.run_agent``.

    Limits apply to the lifetime of this instance. Rejections before a child
    attempt do not consume calls. Failures and partial bodies do consume budget.
    Calls require at least 0.1 seconds; preparation must leave the cleanup
    reserve available before launch. A killed child whose OS reap exceeds that
    reserve is retained by a daemon reaper instead of extending the deadline.
    """

    def __init__(self, directory, *, max_calls=4, max_bytes_per_call=4 * 1024 * 1024,
                 max_total_bytes=12 * 1024 * 1024, max_redirects=3,
                 timeout_seconds=30, max_text_chars=16000, proxy_dns_hosts=()):
        for name, value in (("max_calls", max_calls),
                            ("max_bytes_per_call", max_bytes_per_call),
                            ("max_total_bytes", max_total_bytes),
                            ("max_text_chars", max_text_chars)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(max_redirects) is not int or not 0 <= max_redirects <= 20:
            raise ValueError("max_redirects must be an integer in [0, 20]")
        _positive(timeout_seconds, "timeout_seconds")
        self.proxy_dns_hosts = _proxy_dns_hosts(proxy_dns_hosts)
        self.directory = Path(directory).absolute()
        if (ROOT / "outputs" not in self.directory.parents
                or self.directory.resolve() != self.directory):
            raise ValueError("directory must be a real directory inside project outputs")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_calls = max_calls
        self.max_bytes_per_call = max_bytes_per_call
        self.max_total_bytes = max_total_bytes
        self.max_redirects = max_redirects
        self.timeout_seconds = timeout_seconds
        self.max_text_chars = max_text_chars
        self._stats = {"calls": 0, "successful_calls": 0, "failed_calls": 0,
                       "bytes_downloaded": 0, "successful_images": 0}
        self._image_hashes = set()

    @property
    def stats(self):
        return {**self._stats, "distinct_successful_images": len(self._image_hashes),
                "successful_image_hashes": sorted(self._image_hashes)}

    def _command(self, config):
        return [sys.executable, "-B", "-m", "sdbench.web_fetch", json.dumps(config)]

    def __call__(self, action, remaining_seconds):
        started = time.monotonic()
        _positive(remaining_seconds, "remaining_seconds")
        budget = min(remaining_seconds, self.timeout_seconds)
        if budget < MIN_CALL_SECONDS:
            raise ValueError("web calls require at least 0.1 seconds")
        if not isinstance(action, dict) or action.get("action") not in (
                "visit_page", "view_image", "view_pdf_page"):
            raise ValueError("supported actions are visit_page, view_image and view_pdf_page")
        if action["action"] == "view_pdf_page" and (
                type(action.get("page")) is not int or not 1 <= action["page"] <= 1000):
            raise ValueError("PDF page must be an integer in [1, 1000]")
        url = validate_url(action.get("url"))
        if self._stats["calls"] >= self.max_calls:
            raise ValueError("web call budget exhausted")
        available = min(self.max_bytes_per_call,
                        self.max_total_bytes - self._stats["bytes_downloaded"])
        if available <= 0:
            raise ValueError("web byte budget exhausted")
        deadline = started + budget
        # Leave room for kill/reap and bounded metadata/hash serialization.
        cleanup_seconds = min(0.15, (deadline - started) * 0.25)
        if deadline - time.monotonic() <= cleanup_seconds:
            raise ValueError("web call budget exhausted before launch")
        prefix = time.strftime("%Y%m%d-%H%M%S") + ".web." + uuid.uuid4().hex
        body = self.directory / (prefix + ".body")
        decoded = self.directory / (prefix + ".decoded")
        rendered = self.directory / (prefix + ".png")
        progress = self.directory / (prefix + ".progress.jsonl")
        metadata = self.directory / (prefix + ".json")
        for path in (body, progress):
            with _private_file(path):
                pass
        interruption = None
        attempted = False
        with _private_file(metadata) as metadata_file:
            config = {"action": action["action"], "url": url, "body_path": str(body),
                      "page": action.get("page"), "rendered_path": str(rendered),
                      "deadline_monotonic": deadline - cleanup_seconds,
                      "decoded_path": str(decoded), "max_decoded_bytes": available,
                      "progress_path": str(progress), "max_bytes": available,
                      "max_redirects": self.max_redirects,
                      "max_text_chars": self.max_text_chars,
                      "proxy_dns_hosts": list(self.proxy_dns_hosts),
                      "timeout_seconds": max(0.001, deadline - time.monotonic())}
            result = {"initial_url": url, "final_url": url, "redirects": [],
                      "proxy_dns_hosts": list(self.proxy_dns_hosts), "dns_policy": None,
                      "content_encoding": None, "max_decoded_bytes": available,
                      "http_status": None, "content_type": None, "links": [], "images": []}
            process = None
            try:
                command = self._command(config)
                if deadline - time.monotonic() <= cleanup_seconds:
                    raise ValueError("web call budget exhausted before launch")
                attempted = True
                self._stats["calls"] += 1
                process = subprocess.Popen(command, cwd=ROOT,
                                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                           stderr=subprocess.DEVNULL, start_new_session=True)
                output, _ = process.communicate(timeout=max(
                    0, deadline - cleanup_seconds - time.monotonic()))
                if process.returncode:
                    raise RuntimeError("web child failed")
                result.update(json.loads(output))
            except BaseException as error:
                if process is not None and process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=max(0, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        # Retain ownership even if the OS cannot reap in time.
                        # No blocking wait is added to the calling thread.
                        threading.Thread(target=process.wait, daemon=True,
                                         name=f"web-reaper-{process.pid}").start()
                        result["cleanup_deferred"] = True
                error_type = ("TimeoutError" if isinstance(error, subprocess.TimeoutExpired)
                              else type(error).__name__)
                if not isinstance(error, subprocess.TimeoutExpired):
                    interruption = error
                result.update(exit_code=1, error_type=error_type,
                              error="web operation exceeded deadline" if error_type == "TimeoutError"
                              else "web child failed")
            finally:
                if process is not None and process.stdout is not None:
                    process.stdout.close()
            # The child flushes header evidence before reading any response body.
            for line in progress.read_text(encoding="utf-8").splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # A kill may interrupt the final journal write.
                result.update(event)
            raw = body.read_bytes()
            payload = (decoded if decoded.exists() else body
                       if (result["content_encoding"] or "").strip().lower() in ("", "identity")
                       else None)
            decoded_bytes = payload.read_bytes() if payload is not None else b""
            result.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                          decoded_path=str(payload) if payload is not None else None,
                          decoded_bytes=len(decoded_bytes),
                          decoded_sha256=(hashlib.sha256(decoded_bytes).hexdigest()
                                          if payload is not None else None),
                          body_path=str(body), metadata_path=str(metadata),
                          progress_path=str(progress),
                          elapsed_seconds=time.monotonic() - started)
            if result.get("error_type"):
                result["content"] = f"Web tool error: {result['error_type']}: {result['error']}"
            self._stats["bytes_downloaded"] += len(raw)
            success = result.get("exit_code") == 0
            if attempted:
                self._stats["successful_calls" if success else "failed_calls"] += 1
            if success and action["action"] in ("view_image", "view_pdf_page"):
                if action["action"] == "view_pdf_page":
                    rendered_bytes = rendered.read_bytes()
                    result.update(rendered_path=str(rendered), rendered_bytes=len(rendered_bytes),
                                  rendered_sha256=hashlib.sha256(rendered_bytes).hexdigest(),
                                  source_pdf_sha256=result["decoded_sha256"])
                    result["image_path"] = str(rendered)
                    result["image_sha256"] = result["rendered_sha256"]
                else:
                    result["image_sha256"] = result["decoded_sha256"]
                self._stats["successful_images"] += 1
                self._image_hashes.add(result["image_sha256"])
            metadata_file.write(json.dumps(result, ensure_ascii=True, allow_nan=False).encode("utf-8"))
        if interruption is not None:
            raise interruption
        return result
