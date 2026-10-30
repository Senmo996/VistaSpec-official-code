"""Sequential client for one persistent, isolated inference worker process."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import select
import secrets
import signal
import subprocess
import time

from .contracts import ContractError, request_fingerprint, validate_request, validate_response


class WorkerError(RuntimeError):
    """Worker failure; any received evidence remains available as ``record``."""

    def __init__(self, message, *, record=None):
        super().__init__(message)
        self.record = record


class WorkerResponseError(WorkerError):
    """The worker explicitly reported a failed request, possibly with partial output."""


class WorkerProtocolError(WorkerError):
    """The received record does not match the request or public output protocol."""


class WorkerExitedError(WorkerError):
    """The process exited unsuccessfully or before delivering a requested record."""


class WorkerTimeoutError(WorkerError):
    """The request deadline expired, including time spent writing its input."""


class WorkerEmptyRunError(WorkerError):
    """The client context finished without a completed request."""


class StreamWorkerClient:
    """One serial request at a time; a caller must archive its run before starting.

    Paths are relative to ``cwd``. ``python`` must identify the desired environment
    interpreter: its symlink is deliberately not resolved out of that environment.
    The first request's timeout includes model loading. None disables the request
    deadline; process-exit detection and bounded shutdown remain active.
    """

    def __init__(self, *, python, config, gpu_uuid, log_path, output_path, cwd,
                 request_timeout=1200.0, shutdown_timeout=10.0, gpu_uuids=None):
        self.cwd = Path(cwd).absolute()
        def local(path):
            return Path(os.path.abspath(self.cwd / Path(path)))
        self.python = local(python)
        self.config_path = local(config)
        self.log_path = local(log_path)
        self.output_path = local(output_path)
        if not self.python.is_file():
            raise ValueError(f"python interpreter does not exist: {self.python}")
        if not isinstance(gpu_uuid, str) or not gpu_uuid.startswith(("GPU-", "MIG-")) \
                or "," in gpu_uuid or any(char.isspace() for char in gpu_uuid):
            raise ValueError("gpu_uuid must explicitly select one GPU or MIG UUID")
        self.gpu_uuid = gpu_uuid
        if gpu_uuids is not None:
            if (not isinstance(gpu_uuids, (list, tuple)) or len(gpu_uuids) != 2
                    or any(not isinstance(v, str) or not v.startswith('GPU-')
                           or ',' in v or any(c.isspace() for c in v) for v in gpu_uuids)
                    or len(set(gpu_uuids)) != 2 or gpu_uuids[0] != gpu_uuid):
                raise ValueError('gpu_uuids must select two distinct full GPUs, primary first')
        self.gpu_uuids = list(gpu_uuids) if gpu_uuids is not None else [gpu_uuid]
        for name, value in (("request_timeout", request_timeout),
                            ("shutdown_timeout", shutdown_timeout)):
            if name == "request_timeout" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite positive seconds")
        self.request_timeout = request_timeout
        self.shutdown_timeout = shutdown_timeout
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        for name in ("backend", "method", "model_id"):
            if not isinstance(self.config.get(name), str) or not self.config[name]:
                raise ValueError(f"config.{name} must be a nonempty string")
        if self.log_path == self.output_path:
            raise ValueError("log_path and output_path must be distinct")
        self.worker_session = secrets.token_hex(16)
        self.command = [str(self.python), "-B", "-u", "-m", "sdbench.stream_worker",
                        "--config", str(self.config_path), "--output", str(self.output_path),
                        "--worker-session", self.worker_session]
        self.process = None
        self._log = self._output = None
        self._pending = b""
        self._closed = False
        self._received = 0
        self._sending = False

    @property
    def returncode(self):
        return None if self.process is None else self.process.poll()

    def __enter__(self):
        if self.process is not None or self._closed:
            raise WorkerError("a StreamWorkerClient can only be started once")
        for path in (self.log_path, self.output_path):
            if os.path.lexists(path):
                raise FileExistsError(f"refusing to overwrite existing worker artifact: {path}")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("xb", buffering=0)
        environment = os.environ.copy()
        environment.update(CUDA_VISIBLE_DEVICES=','.join(self.gpu_uuids), PYTHONUNBUFFERED="1")
        try:
            self.process = subprocess.Popen(
                self.command, cwd=self.cwd, env=environment, stdin=subprocess.PIPE,
                stdout=self._log, stderr=subprocess.STDOUT, bufsize=0, start_new_session=True)
            os.set_blocking(self.process.stdin.fileno(), False)
        except BaseException:
            self.close(graceful=False)
            raise
        return self

    def _remaining(self, deadline):
        if deadline is None:
            return math.inf
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise WorkerTimeoutError(
                f"worker request timed out after {self.request_timeout}s; "
                f"log={self.log_path}; output={self.output_path}")
        return remaining

    def _exited(self):
        return WorkerExitedError(
            f"worker exited before a response (exit_code={self.returncode}); "
            f"log={self.log_path}; output={self.output_path}")

    def _write(self, data, deadline):
        offset = 0
        descriptor = self.process.stdin.fileno()
        while offset < len(data):
            if self.process.poll() is not None:
                raise self._exited()
            _, writable, _ = select.select(
                [], [descriptor], [], min(self._remaining(deadline), 0.05))
            if not writable:
                continue
            try:
                offset += os.write(descriptor, data[offset:offset + 65536])
            except BlockingIOError:
                continue
            except BrokenPipeError as error:
                raise self._exited() from error
        self.process.stdin.flush()

    def _read_line(self):
        if self._output is None:
            try:
                self._output = self.output_path.open("rb", buffering=0)
            except FileNotFoundError:
                return None
        self._pending += self._output.read()
        if b"\n" not in self._pending:
            return None
        line, self._pending = self._pending.split(b"\n", 1)
        return line

    def _receive(self, deadline):
        while True:
            self._remaining(deadline)
            line = self._read_line()
            if line is not None:
                try:
                    return json.loads(line)
                except (ValueError, UnicodeError, RecursionError) as error:
                    raise WorkerProtocolError(f"worker output is not valid JSON: {error}") from error
            if self.process.poll() is not None:
                # The process can exit between the first file read and poll().
                line = self._read_line()
                if line is not None:
                    try:
                        return json.loads(line)
                    except (ValueError, UnicodeError, RecursionError) as error:
                        raise WorkerProtocolError(
                            f"worker output is not valid JSON: {error}") from error
                raise self._exited()
            time.sleep(min(self._remaining(deadline), 0.02))

    def _validate(self, record, request):
        if not isinstance(record, dict) or not isinstance(record.get("response"), dict) \
                or "cycles" not in record:
            raise WorkerProtocolError("worker record must contain response and cycles", record=record)
        if record.get("worker_session") != self.worker_session:
            raise WorkerProtocolError("response belongs to a different worker session", record=record)
        response = record["response"]
        if response.get("request_id") != request["request_id"]:
            raise WorkerProtocolError("worker response request_id differs from request", record=record)
        try:
            if not isinstance(record["cycles"], list):
                raise ContractError("worker cycles must be a trace list")
            validate_response(response, request=request, cycles=record["cycles"])
            for key, expected in (("backend", self.config["backend"]),
                                  ("method", self.config["method"]),
                                  ("model", self.config["model_id"])):
                if response.get(key) != expected:
                    raise ContractError(f"worker response {key} differs from config")
            if response.get("status") == "ok":
                expected = request_fingerprint(request)
                if response.get("request_fingerprint") != expected or \
                        request_fingerprint(response.get("request")) != expected:
                    raise ContractError("worker response request fingerprint differs from request")
        except (ContractError, TypeError, ValueError, RecursionError) as error:
            if response.get("status") == "error":
                failure = WorkerResponseError(
                    f"worker reported an error; retained evidence also fails validation: {error}",
                    record=record)
                failure.validation_error = str(error)
                raise failure from error
            raise WorkerProtocolError(f"worker protocol validation failed: {error}",
                                      record=record) from error
        if response["status"] == "error":
            raise WorkerResponseError(f"worker request failed: {response.get('error')}", record=record)

    def send(self, request):
        """Return the unchanged response/cycles record or raise an explicit failure.

        WorkerResponseError retains the raw record and allows the next request.
        Timeouts, process exit and corrupt protocol terminate this process group.
        """
        if self.process is None or self._closed:
            raise WorkerError("worker client is not running")
        if self._sending:
            raise WorkerError("concurrent send calls are unsupported")
        normalized = validate_request(request)
        data = (json.dumps(normalized, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        deadline = (None if self.request_timeout is None
                    else time.monotonic() + self.request_timeout)
        self._sending = True
        try:
            if self.process.poll() is not None:
                raise self._exited()
            self._write(data, deadline)
            record = self._receive(deadline)
            self._received += 1
            self._validate(record, normalized)
            return record
        except WorkerResponseError:
            raise
        except BaseException as error:
            try:
                self.close(graceful=False)
            except Exception as cleanup_error:
                error.cleanup_error = str(cleanup_error)
            raise
        finally:
            self._sending = False

    def _signal_group(self, sig):
        try:
            os.killpg(self.process.pid, sig)
            return True
        except ProcessLookupError:
            return False

    def close(self, *, graceful=True):
        """Close stdin, bound EOF/TERM waits, then KILL any remaining group members.

        Return the actual exit code; never remove logs or partially written output.
        Context exit additionally rejects nonzero and empty runs.
        """
        if self._closed:
            return self.returncode
        try:
            if self.process is not None:
                try:
                    if self.process.stdin is not None and not self.process.stdin.closed:
                        self.process.stdin.close()
                    if graceful and self.process.poll() is None:
                        try:
                            self.process.wait(timeout=self.shutdown_timeout)
                        except subprocess.TimeoutExpired:
                            pass
                    if self._signal_group(signal.SIGTERM) and self.process.poll() is None:
                        try:
                            self.process.wait(timeout=self.shutdown_timeout)
                        except subprocess.TimeoutExpired:
                            pass
                finally:
                    # Reap descendants even after leader exit or an interrupted wait.
                    self._signal_group(signal.SIGKILL)
                    self.process.wait(timeout=self.shutdown_timeout)
        finally:
            self._closed = self.process is None or self.process.poll() is not None
            if self._output is not None:
                self._output.close()
            if self._log is not None:
                self._log.close()
        return self.returncode

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            code = self.close(graceful=exc_type is None)
        except Exception as error:
            if exc_value is None:
                raise
            exc_value.cleanup_error = str(error)
            return False
        if exc_type is None:
            if not self._received:
                raise WorkerEmptyRunError(
                    f"worker context completed without responses (exit_code={code}); log={self.log_path}")
            if code != 0:
                raise WorkerExitedError(f"worker exited with exit_code={code}; log={self.log_path}")
        return False
