"""Small, offline Linux command sandbox for one SWE development repository.

The controller owns workspace, environment and log paths. Agent input consists
only of argv, a relative cwd and bounded execution/output limits.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]


def _within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


class Sandbox:
    """Execute commands with no host home, project root, GPU or network mounts."""

    def __init__(self, workspace, python_env, log_dir):
        self.workspace = Path(workspace).absolute()
        self.python_env = Path(python_env).absolute()
        self.log_dir = Path(log_dir).absolute()
        tmp = ROOT / "outputs/tmp"
        try:
            parts = self.workspace.relative_to(tmp).parts
        except ValueError:
            parts = ()
        if (len(parts) != 3 or parts[0] not in {"smoke", "debug", "formal"}
                or parts[2] != "repo" or not self.workspace.is_dir()
                or self.workspace.resolve() != self.workspace):
            raise ValueError("workspace must be a real per-run outputs/tmp/<type>/<tag>/repo")
        if (not _within(self.python_env, ROOT / "envs")
                or self.python_env.resolve() != self.python_env
                or not (self.python_env / "pyvenv.cfg").is_file()
                or (self.python_env / "bin/python").resolve() != Path("/usr/bin/python3.10")):
            raise ValueError("expected a project venv using system Python 3.10")
        if (not _within(self.log_dir, ROOT / "outputs/logs")
                or self.log_dir.resolve() != self.log_dir or not self.log_dir.is_dir()):
            raise ValueError("logs must use a real directory under outputs/logs")

    def _command(self, argv, cwd):
        if (not isinstance(argv, (list, tuple)) or not argv
                or any(not isinstance(value, str) or "\0" in value for value in argv)):
            raise ValueError("argv must be a nonempty sequence of strings")
        relative = Path(cwd)
        resolved = (self.workspace / relative).resolve()
        if (relative.is_absolute() or ".." in relative.parts
                or not _within(resolved, self.workspace) or not resolved.is_dir()):
            raise ValueError("cwd must remain inside the repository")
        command = [
            "/usr/bin/bwrap", "--unshare-user", "--unshare-pid", "--unshare-net",
            "--unshare-ipc", "--unshare-uts", "--new-session", "--die-with-parent",
            "--cap-drop", "ALL", "--clearenv",
        ]
        for directory in ("/usr", "/bin", "/lib", "/lib64"):
            if Path(directory).exists():
                command += ["--ro-bind", directory, directory]
        command += [
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--dir", "/tmp/home", "--ro-bind", str(self.python_env), "/opt/venv",
            "--bind", str(self.workspace), "/workspace",
            "--setenv", "PATH", "/opt/venv/bin:/usr/bin:/bin",
            "--setenv", "HOME", "/tmp/home",
            "--setenv", "LANG", "C.UTF-8",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "PYTHONNOUSERSITE", "1",
            "--setenv", "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1",
            "--setenv", "PYTHONPATH", "/workspace/src:/workspace",
            "--chdir", "/workspace/" + str(relative), "--",
        ]
        return command + list(argv)

    def run(self, argv, *, cwd=".", timeout_seconds=30, max_output_bytes=8192):
        """Return a byte-bounded preview; keep combined stdout/stderr in full.

        Logs use exclusive unique names and are never exposed inside the sandbox.
        Timeout stops the bwrap process group; its PID namespace reaps descendants,
        including children that changed their own process group or session.
        """
        if (isinstance(timeout_seconds, bool)
                or not isinstance(timeout_seconds, (int, float))
                or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 300):
            raise ValueError("timeout_seconds must be finite and in (0, 300]")
        if (type(max_output_bytes) is not int
                or not 0 <= max_output_bytes <= 1048576):
            raise ValueError("max_output_bytes must be an integer in [0, 1048576]")
        command = self._command(argv, cwd)
        log_path = self.log_dir / (
            time.strftime("%Y%m%d-%H%M%S") + ".swe-tool." + uuid.uuid4().hex + ".log")
        started = time.monotonic()
        preview = bytearray()
        output_bytes = 0
        timed_out = False
        process = None
        with log_path.open("xb") as log, selectors.DefaultSelector() as selector:
            try:
                process = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, start_new_session=True,
                    env={"PATH": "/usr/bin:/bin"})
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map():
                    remaining = timeout_seconds - (time.monotonic() - started)
                    if remaining <= 0 and not timed_out:
                        timed_out = True
                        self._kill(process)
                    for key, _ in selector.select(timeout=max(0, min(remaining, 0.05))):
                        chunk = os.read(key.fileobj.fileno(), 65536)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            break
                        log.write(chunk)
                        output_bytes += len(chunk)
                        preview.extend(chunk[:max(0, max_output_bytes - len(preview))])
                try:
                    process.wait(timeout=max(0.001, timeout_seconds - (time.monotonic() - started)))
                except subprocess.TimeoutExpired:
                    timed_out = True
                    self._kill(process)
                    process.wait()
            finally:
                if process is not None:
                    # Do not signal a group after wait() has reaped its leader.
                    if process.returncode is None:
                        self._kill(process)
                    process.wait()
                    process.stdout.close()
        return {
            "argv": list(argv), "cwd": cwd, "exit_code": process.returncode,
            "timed_out": timed_out, "elapsed_seconds": time.monotonic() - started,
            "output": bytes(preview).decode("utf-8", errors="ignore"),
            "output_bytes": output_bytes, "truncated": output_bytes > len(preview),
            "log_path": str(log_path),
        }

    @staticmethod
    def _kill(process):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
