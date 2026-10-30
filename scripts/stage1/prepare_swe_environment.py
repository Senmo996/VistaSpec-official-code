#!/usr/bin/env python3
"""Prepare one pinned SWE dev repository and run a bounded offline CPU smoke."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdbench.swe_tools import Sandbox
from scripts.stage1.prepare_benchmark_data import remaining_seconds, run_with_deadline

TASK_ID = "marshmallow-code__marshmallow-1359"
COMMIT = "b40a0f4e33823e6d0f341f7e8684e359a99060d1"
SETUP_COMMIT = "8b3a32614fd4a74e93e9a63a042e74c1fea34466"
VERSION = "marshmallow-b40a0f4e3382-v1"
PACKAGES = {
    "pytest": "7.4.4", "iniconfig": "2.0.0", "packaging": "24.2",
    "pluggy": "1.5.0", "exceptiongroup": "1.2.2", "tomli": "2.2.1",
    "pytz": "2024.2", "simplejson": "3.19.3",
}
PYTEST_CACHE_FILES = frozenset({
    ".pytest_cache/.gitignore", ".pytest_cache/CACHEDIR.TAG",
    ".pytest_cache/README.md", ".pytest_cache/v/cache/nodeids",
    ".pytest_cache/v/cache/stepwise",
})


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def validate_archive_members(members, expected_root):
    """Reject links, devices, path traversal and oversized expanded snapshots."""
    total = 0
    for member in members:
        path = PurePosixPath(member.name)
        if (path.is_absolute() or ".." in path.parts or not path.parts
                or path.parts[0] != expected_root
                or not (member.isfile() or member.isdir())):
            raise ValueError("unsupported or unsafe source archive member")
        total += member.size
    if total > 100 * 1024 * 1024:
        raise ValueError("source archive expands beyond the 100 MiB limit")


def select_wheel(candidates):
    compatible = [item for item in candidates if
                  item["filename"].endswith(("-py3-none-any.whl", "-py2.py3-none-any.whl"))]
    if not compatible:
        compatible = [item for item in candidates if
                      "-cp310-cp310-" in item["filename"]
                      and "manylinux_2_17_x86_64" in item["filename"]]
    if not compatible:
        raise RuntimeError("no pinned compatible wheel")
    return sorted(compatible, key=lambda item: item["filename"])[0]


class Downloads:
    def __init__(self, directory, deadline, max_bytes, reuse=None):
        self.directory = directory
        self.deadline = deadline
        self.max_bytes = max_bytes
        self.bytes = 0
        self.records = []
        self.reuse = reuse

    def get(self, url, filename):
        if self.reuse and (self.reuse / ("attempt1-" + filename)).is_file():
            original = self.reuse / ("attempt1-" + filename)
            target = self.directory / original.name
            shutil.copy2(original, target)
            self.records.append({
                "url": url, "path": str(target.relative_to(ROOT)), "bytes": target.stat().st_size,
                "sha256": digest(target), "reused_from": str(original.relative_to(ROOT)),
                "new_download_bytes": 0,
            })
            return target
        for attempt in (1, 2):
            target = self.directory / f"attempt{attempt}-{filename}"
            if target.exists():
                raise FileExistsError(target)
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "sdbench-dev-setup"})
                with urllib.request.urlopen(
                        request, timeout=min(30, remaining_seconds(self.deadline))) as response, \
                        target.open("xb") as stream:
                    while True:
                        remaining_seconds(self.deadline)
                        allowance = self.max_bytes - self.bytes
                        if allowance <= 0:
                            raise RuntimeError("download byte budget exhausted")
                        chunk = response.read(min(65536, allowance))
                        if not chunk:
                            break
                        stream.write(chunk)
                        self.bytes += len(chunk)
                record = {"url": url, "path": str(target.relative_to(ROOT)),
                          "bytes": target.stat().st_size, "sha256": digest(target),
                          "attempt": attempt}
                self.records.append(record)
                return target
            except Exception as error:
                print(f"download attempt={attempt} error={type(error).__name__}", flush=True)
                if attempt == 2 or self.bytes >= self.max_bytes:
                    raise


def checked(command, deadline, cwd=None):
    print("command=" + shlex.join(map(str, command)), flush=True)
    result = subprocess.run(
        list(map(str, command)), cwd=cwd, timeout=min(120, remaining_seconds(deadline)),
        check=True, env={**os.environ, "PIP_NO_INDEX": "1",
                        "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    remaining_seconds(deadline)
    return result


def collect_tests(sandbox, timeout_seconds):
    result = sandbox.run(
        ["pytest", "-o", "addopts=", "--collect-only", "-q"],
        timeout_seconds=timeout_seconds, max_output_bytes=4096)
    nodeids = [line.strip() for line in Path(result["log_path"]).read_text().splitlines()
               if line.startswith("tests/") and "::" in line]
    return result, nodeids


def _validate_tree(directory, entries, *, read_only, allowed_cache=()):
    directory = Path(directory).absolute()
    if directory.resolve() != directory or not directory.is_dir():
        raise ValueError("snapshot must be a real directory")
    allowed_cache = set(allowed_cache)
    expected_dirs = {"."}
    for name in set(entries) | allowed_cache:
        expected_dirs.update(str(parent) for parent in PurePosixPath(name).parents)
    found = set()
    ignored = []
    for item in [directory, *directory.rglob("*")]:
        relative = item.relative_to(directory).as_posix()
        info = item.lstat()
        if stat.S_ISLNK(info.st_mode) or not (
                stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
            raise ValueError("snapshot contains a link or special file")
        if read_only and info.st_mode & 0o222:
            raise ValueError("source snapshot must remain read-only")
        if stat.S_ISDIR(info.st_mode):
            if relative not in expected_dirs:
                raise ValueError("snapshot contains an unlisted directory")
            continue
        if info.st_nlink != 1:
            raise ValueError("snapshot contains a hard link")
        if relative in allowed_cache:
            ignored.append(relative)
            continue
        if relative not in entries:
            raise ValueError("snapshot contains an unlisted file")
        expected = entries[relative]
        if info.st_size != expected["bytes"] or digest(item) != expected["sha256"]:
            raise ValueError("snapshot content differs from source manifest")
        found.add(relative)
    if found != set(entries):
        raise ValueError("snapshot is missing a manifest file")
    return {"file_count": len(found), "ignored_cache_files": sorted(ignored)}


def validate_repository(repository, *, expected_manifest_sha256=None):
    """Check fixed identity and exact, read-only source files before any execution."""
    repository = Path(repository).absolute()
    manifest_path = repository / "manifest.json"
    if (manifest_path.resolve() != manifest_path or not manifest_path.is_file()
            or not stat.S_ISREG(manifest_path.lstat().st_mode)):
        raise ValueError("source manifest must be a real file")
    manifest_hash = digest(manifest_path)
    if expected_manifest_sha256 is not None and manifest_hash != expected_manifest_sha256:
        raise ValueError("source manifest changed since run preparation")
    manifest = json.loads(manifest_path.read_text())
    identity = {"instance_id": TASK_ID, "repo": "marshmallow-code/marshmallow",
                "base_commit": COMMIT, "environment_setup_commit": SETUP_COMMIT,
                "version": "3.0"}
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError("source manifest differs from the fixed development task")
    entries = {}
    for entry in manifest.get("files", []):
        relative = PurePosixPath(entry["path"])
        name = relative.as_posix()
        checksum = entry.get("sha256")
        if (relative.is_absolute() or ".." in relative.parts or not relative.parts
                or name in entries or type(entry.get("bytes")) is not int
                or entry["bytes"] < 0 or not isinstance(checksum, str)
                or len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum)):
            raise ValueError("invalid source manifest entry")
        entries[name] = entry
    if not entries:
        raise ValueError("source manifest must list files")
    checked = _validate_tree(repository / "source", entries, read_only=True)
    return entries, {
        **identity, "manifest_path": str(manifest_path), "manifest_sha256": manifest_hash,
        "files_sha256": hashlib.sha256(json.dumps(
            manifest["files"], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "file_count": checked["file_count"], "read_only": True,
    }


def validate_workspace(workspace, entries):
    """Allow only five known regenerable pytest cache files beyond the source."""
    return _validate_tree(workspace, entries, read_only=False, allowed_cache=PYTEST_CACHE_FILES)


def prepare(run_dir, deadline):
    config = json.loads((run_dir / "run.json").read_text())
    metadata = json.loads((ROOT / config["dataset_manifest"]).read_text())
    rows = [row for row in metadata["infrastructure"] if row["instance_id"] == TASK_ID]
    expected = {"instance_id": TASK_ID, "repo": "marshmallow-code/marshmallow",
                "base_commit": COMMIT, "environment_setup_commit": SETUP_COMMIT,
                "version": "3.0"}
    if metadata["split"] != "dev" or rows != [expected]:
        raise ValueError("fixed development task metadata mismatch")
    if config.get("verify_existing"):
        return verify_environment(run_dir, config, deadline, 0)
    destination = ROOT / config["repository_path"]
    destination.mkdir(parents=True, exist_ok=False)
    downloads_dir = destination / "downloads"
    downloads_dir.mkdir()
    (downloads_dir / "README.md").write_text(
        "# 固定来源下载\n\n源码 archive、PyPI metadata 与 wheel；"
        "manifest.json 记录 URL、大小、SHA-256 与尝试次数。文件在准备结束后只读。\n")
    reuse = ROOT / config["reuse_downloads_from"] if config.get("reuse_downloads_from") else None
    downloader = Downloads(downloads_dir, deadline, config["budget"]["max_download_bytes"], reuse)
    source_url = f"https://codeload.github.com/marshmallow-code/marshmallow/tar.gz/{COMMIT}"
    archive = downloader.get(source_url, "source.tar.gz")
    extracted_name = "marshmallow-" + COMMIT
    with tarfile.open(archive, "r:gz") as stream:
        validate_archive_members(stream.getmembers(), extracted_name)
        stream.extractall(destination)
    source = destination / "source"
    (destination / extracted_name).rename(source)
    source_files = [
        {"path": str(path.relative_to(source)), "bytes": path.stat().st_size,
         "sha256": digest(path)}
        for path in sorted(source.rglob("*")) if path.is_file()
    ]
    wheel_paths = []
    for name, version in PACKAGES.items():
        info = downloader.get(f"https://pypi.org/pypi/{name}/{version}/json",
                              f"{name}-{version}.json")
        candidates = json.loads(info.read_text())["urls"]
        selected = select_wheel(candidates)
        downloaded = downloader.get(selected["url"], selected["filename"])
        if digest(downloaded) != selected["digests"]["sha256"]:
            raise ValueError("wheel hash mismatch")
        # pip validates wheel filenames; keep attempt names as original evidence.
        wheel = downloads_dir / selected["filename"]
        os.link(downloaded, wheel)
        wheel_paths.append(wheel)
    environment = ROOT / config["environment_path"]
    if environment.exists():
        raise FileExistsError("environment exists; use a new explicitly configured environment")
    checked(["/usr/bin/python3.10", "-m", "venv", "--without-pip", environment], deadline)
    pip_wheel = Path("/usr/share/python-wheels/pip-22.0.2-py3-none-any.whl")
    setuptools_wheel = Path("/usr/share/python-wheels/setuptools-59.6.0-py3-none-any.whl")
    # Run the installed system wheel directly; no ensurepip/system package change.
    checked([environment / "bin/python", str(pip_wheel) + "/pip", "install",
             "--no-index", "--no-deps", pip_wheel, setuptools_wheel, *wheel_paths], deadline)
    # Console entry points must work after the venv is mounted at /opt/venv.
    for name in ("pytest", "py.test"):
        entry = environment / "bin" / name
        lines = entry.read_text().splitlines(keepends=True)
        entry.write_text("#!/usr/bin/env python\n" + "".join(lines[1:]))
    (environment / "README.md").write_text(
        "# SWE marshmallow CPU 环境\n\n系统 Python 3.10 的独立 venv；"
        "bin/lib/include 为 Python 和 pip 管理的目录，pyvenv.cfg 是环境入口。\n"
        "仅安装固定 pytest/pytz/simplejson 与依赖；测试仓库通过沙箱 PYTHONPATH 加载。"
        "pytest 入口的 shebang 使用沙箱 PATH，宿主上使用 bin/python -m pytest。\n")
    workspace = ROOT / config["workspace_path"]
    workspace.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, workspace)
    (workspace.parent / "README.md").write_text(
        "# SWE 单次工作目录\n\n[repo/](repo/README.rst) 是固定 base commit 的可写工作副本，"
        "保留上游目录结构；所有命令限制在该目录的 bwrap 挂载中。"
        "source 原件与评分数据不会挂载。新增运行另建 RUN_TAG。\n")
    source_manifest = {
        **expected, "run_tag": config["run_tag"], "run_type": "smoke",
        "source_url": source_url, "archive_sha256": digest(archive),
        "files": source_files, "downloads": downloader.records,
        "download_bytes": downloader.bytes, "packages": PACKAGES,
        "python": "/usr/bin/python3.10", "setup_commit_recorded_only": True,
        "gold_or_test_patch_read": False, "official_swe_evaluation": False,
        "bootstrap": [{"path": str(p), "sha256": digest(p)}
                      for p in (pip_wheel, setuptools_wheel)],
    }
    write_json(destination / "manifest.json", source_manifest)
    (destination / "README.md").write_text(
        "# Marshmallow 固定开发快照\n\n"
        f"任务 `{TASK_ID}`，base commit `{COMMIT}`。\n\n"
        "- [source/](source/README.rst)：只读上游源码，原有 src/tests/docs 等结构不改写。\n"
        "- [downloads/](downloads/README.md)：原始 archive 与固定依赖下载。\n"
        "- [manifest.json](manifest.json)：来源、哈希、依赖与下载预算实测。\n\n"
        "只下载 base commit，未读取 SWE gold patch/test_patch；setup commit 仅记录，"
        "本环境并非官方 SWE Docker 复现。新增版本使用新目录。\n")
    for path in destination.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
        elif path.is_dir():
            path.chmod(0o555)
    destination.chmod(0o555)
    return verify_environment(run_dir, config, deadline, downloader.bytes)


def verify_environment(run_dir, config, deadline, download_bytes):
    if config.get("task_id") != TASK_ID or config.get("base_commit", COMMIT) != COMMIT:
        raise ValueError("run does not identify the fixed development task")
    expected_hash = config.get("source_manifest_sha256")
    if config.get("verify_existing") and not expected_hash:
        raise ValueError("existing-resource verification requires a pinned manifest SHA-256")
    entries, source_validation = validate_repository(
        ROOT / config["repository_path"], expected_manifest_sha256=expected_hash)
    workspace = ROOT / config["workspace_path"]
    environment = ROOT / config["environment_path"]
    if not os.path.lexists(workspace):
        source = ROOT / config["repository_path"] / "source"
        workspace.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, workspace)
        for path in workspace.rglob("*"):
            path.chmod(path.stat().st_mode | 0o200)
        workspace.chmod(0o755)
        (workspace.parent / "README.md").write_text(
            "# SWE 单次工作目录\n\n[repo/](repo/README.rst) 是只读固定源码的可写副本，"
            "保留上游目录组织；仅 repo 挂载入工具沙箱。新增运行使用独立 RUN_TAG。\n")
    workspace_validation = validate_workspace(workspace, entries)
    write_json(run_dir / "source-validation.json", {
        "source": source_validation, "workspace_before_execution": workspace_validation,
        "cache_policy": sorted(PYTEST_CACHE_FILES),
    })
    log_dir = (ROOT / config["log_path"]).parent
    sandbox = Sandbox(workspace, environment, log_dir)
    results = []

    def execute(argv, limit=60):
        result = sandbox.run(argv, timeout_seconds=min(limit, remaining_seconds(deadline)),
                             max_output_bytes=4096)
        results.append(result)
        print(json.dumps(result), flush=True)
        if result["exit_code"] != 0:
            raise RuntimeError("sandbox command failed; inspect command log")
        return result

    imports = execute(["python", "-c",
                       "import marshmallow, pytest, pytz, simplejson, sys;"
                       "print(sys.version); print('marshmallow', marshmallow.__version__);"
                       "print('pytest', pytest.__version__)"])
    sentinel = workspace.parent / "host-only-sentinel"
    sentinel.write_text("host-only isolation sentinel\n")
    paths = [str(ROOT), str(Path.home()), str(sentinel),
             str(ROOT / config["dataset_manifest"]), "/dev/nvidia0",
             "/proc/1/root" + str(sentinel)]
    probe = """import os,socket,json
paths = %r
state = {p: os.path.exists(p) for p in paths}
try:
    socket.create_connection(("1.1.1.1",443),timeout=0.2)
    state["network"] = True
except OSError:
    state["network"] = False
print(json.dumps(state))
assert not any(state.values())
""" % paths
    isolation = execute(["python", "-c", probe])
    collection, nodeids = collect_tests(sandbox, min(60, remaining_seconds(deadline)))
    results.append(collection)
    print(json.dumps(collection), flush=True)
    if collection["exit_code"] != 0 or len(nodeids) < 3:
        raise RuntimeError("fewer than three original tests collected")
    selected = nodeids[:3]
    tests = execute(["pytest", "-q", *selected])
    version_record = subprocess.check_output(
        [str(environment / "bin/python"), "-m", "pip", "freeze"],
        timeout=min(10, remaining_seconds(deadline)), text=True)
    write_json(run_dir / "environment.json", {
        "python_version": imports["output"], "pip_freeze": version_record.splitlines(),
        "environment_path": config["environment_path"],
    })
    write_json(run_dir / "commands.json", results)
    return {
        "passed": True, "repository_path": config["repository_path"],
        "environment_path": config["environment_path"], "workspace_path": config["workspace_path"],
        "download_bytes": download_bytes, "collected_original_tests": len(nodeids),
        "selected_original_tests": selected, "executed_original_tests": 3,
        "isolation": json.loads(isolation["output"]), "commands": "commands.json",
        "pytest_output": tests["output"],
        "source_validation": source_validation, "workspace_validation": workspace_validation,
        "source_validation_path": "source-validation.json",
        "official_swe_evaluation": False, "gold_or_test_patch_read": False,
    }


def create_run(version=VERSION, reuse_downloads_from=None, verify_existing=False):
    repository_path = "outputs/data/swe-bench-repositories/" + version
    evidence = None
    if verify_existing:
        _, evidence = validate_repository(ROOT / repository_path)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    tag = stamp + "-swe-marshmallow-environment"
    launch_id = stamp + "-" + uuid.uuid4().hex[:6]
    run_dir = ROOT / "outputs/experiments/smoke/swe-environment" / tag
    run_dir.mkdir(parents=True, exist_ok=False)
    logs = ROOT / "outputs/logs/other/smoke"
    logs.mkdir(parents=True, exist_ok=True)
    prefix = logs / f"{tag}.{launch_id}"
    command = ["/usr/bin/python3.10", "-B", "scripts/stage1/prepare_swe_environment.py",
               str(run_dir.relative_to(ROOT))]
    config = {
        "run_tag": tag, "run_type": "smoke", "launch_id": launch_id,
        "purpose": ("Verify the existing offline SWE environment without downloads or installation"
                    if verify_existing else
                    "Prepare one offline SWE dev repository and verify CPU tool isolation"),
        "task_id": TASK_ID, "base_commit": COMMIT, "command": command,
        "budget": {"max_seconds": 600,
                   "max_download_bytes": 0 if verify_existing else 100 * 1024 * 1024,
                   "max_attempts_per_resource": 2, "gpu_devices": [],
                   "model_calls": 0, "paid_calls": 0, "executed_original_tests": 3},
        "dataset_manifest": "outputs/data/swe-bench-lite/b0dde1093fe4-dev-v1/manifest.json",
        "repository_path": repository_path,
        "source_manifest_sha256": evidence["manifest_sha256"] if evidence else None,
        "reuse_downloads_from": reuse_downloads_from,
        "verify_existing": verify_existing,
        "environment_path": "envs/swe-marshmallow-py310",
        "workspace_path": f"outputs/tmp/smoke/{tag}/repo",
        "log_path": str(prefix.relative_to(ROOT)) + ".launcher.log",
        "status_path": str(prefix.relative_to(ROOT)) + ".status",
        "tmux_session": "swe-environment-" + tag,
        "official_swe_evaluation": False,
        "acceptance": ["fixed source hashes", "isolated import and pytest collection",
                       "three original repository tests", "host and network isolation"],
        "source_sha256": {
            name: digest(ROOT / name) for name in
            ("scripts/stage1/prepare_swe_environment.py", "sdbench/swe_tools.py",
             "tests/test_swe_tools.py", "scripts/stage1/prepare_benchmark_data.py")
        },
    }
    write_json(run_dir / "run.json", config)
    (run_dir / "README.md").write_text(
        "# SWE 环境 CPU smoke\n\n"
        "[run.json](run.json) 保存预算与命令；运行后 summary.json 保存检查结论，"
        "commands.json 保存沙箱命令与完整日志入口，environment.json 保存实际环境。"
        "source-validation.json 保存执行前的来源、哈希、文件数量及缓存忽略清单。"
        "本目录按运行归档，没有手工子目录；不产生 SWE 官方得分。\n")
    launcher = run_dir / "launch.sh"
    launcher.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\n"
        "cd " + shlex.quote(str(ROOT)) + "\n"
        "exec bash scripts/launch_job.sh "
        + shlex.join([tag, config["status_path"], *command])
        + " > " + shlex.quote(config["log_path"]) + " 2>&1\n")
    print(json.dumps({
        "run_dir": str(run_dir.relative_to(ROOT)), **{
            key: config[key] for key in ("run_tag", "tmux_session", "log_path", "status_path")},
        "launch_command": ["tmux", "new-session", "-d", "-s", config["tmux_session"],
                           "-c", str(ROOT), "bash", str(launcher)],
    }, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?")
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--reuse-downloads-from")
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args(argv)
    if args.create:
        return create_run(args.version, args.reuse_downloads_from, args.verify_existing)
    if not args.run_dir:
        parser.error("run_dir or --create is required")
    started = time.monotonic()
    run_dir = Path(args.run_dir).resolve()
    config = json.loads((run_dir / "run.json").read_text())
    budget = config["budget"]
    if (config["run_type"] != "smoke" or budget["max_seconds"] != 600
            or budget["max_download_bytes"] !=
                (0 if config.get("verify_existing") else 100 * 1024 * 1024)
            or budget["max_attempts_per_resource"] != 2):
        raise ValueError("unexpected preparation budget")
    summary = {"run_tag": config["run_tag"], "run_type": "smoke",
               "log_path": config["log_path"], "status_path": config["status_path"]}
    exit_code = 1
    try:
        summary.update(run_with_deadline(
            lambda: prepare(run_dir, started + 600), started + 600))
        exit_code = 0
    except BaseException as error:
        summary.update(passed=False, error_type=getattr(error, "error_type", type(error).__name__),
                       timed_out=isinstance(error, TimeoutError))
        print("preparation failed: " + str(summary["error_type"]), flush=True)
    finally:
        summary.update(exit_code=exit_code, elapsed_seconds=time.monotonic() - started,
                       finished_at=datetime.now().astimezone().isoformat())
        write_json(run_dir / "summary.json", summary)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
