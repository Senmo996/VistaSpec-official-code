#!/usr/bin/env python3
"""Archive read-only SWE execution prerequisites on the current host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
import uuid

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def directory(path, description):
    path.mkdir(parents=True, exist_ok=True)
    readme = path / 'README.md'
    if not readme.exists():
        readme.write_text(description + '\n')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sudo', action='store_true', help='Also probe namespace creation as root using noninteractive sudo; no configuration changes')
    args = parser.parse_args()
    tag = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S') + '-swe-host-preflight-' + uuid.uuid4().hex[:6]
    launch_id = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
    topic = directory(ROOT / 'outputs/experiments/smoke/swe-environment',
                      '# SWE execution environment checks\n\nEach dated subdirectory contains run.json, summary.json and diagnostic evidence. New checks use a new RUN_TAG.')
    out = topic / tag
    out.mkdir()
    logs = ROOT / 'outputs/logs/other/smoke'
    logs.mkdir(parents=True, exist_ok=True)
    prefix = logs / (tag + '.' + launch_id)
    log = Path(str(prefix) + '.launcher.log')
    status = Path(str(prefix) + '.status')
    run = {'run_tag': tag, 'run_type': 'smoke', 'purpose': 'Check whether existing SWE sandbox and inputs can execute on this server before using models',
           'command': [sys.executable, '-B', str(Path(__file__).resolve()), *sys.argv[1:]],
           'created_at': now(), 'launch_id': launch_id,
           'budget': {'gpu_count': 0, 'model_calls': 0, 'downloads': 0, 'retries': 0, 'command_seconds': 5, 'max_commands': 8 if args.sudo else 3},
           'sudo_probe': args.sudo,
           'acceptance': ['Namespace creation succeeds', 'Project bwrap binary exists', 'Fixed SWE development inputs and CPU environment exist'],
           'logs': {'launcher': str(log), 'status': str(status)},
           'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write(out / 'run.json', run)
    evidence, failures, error = {}, [], None
    code = 1
    with log.open('x') as handle:
        handle.write(json.dumps(run, ensure_ascii=False) + '\n')
        try:
            def probe(argv):
                result = subprocess.run(argv, capture_output=True, text=True, timeout=5, cwd=ROOT)
                value = {'command': argv, 'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
                handle.write(json.dumps(value) + '\n'); handle.flush()
                return value
            evidence['tools'] = {name: shutil.which(name) for name in ('unshare', 'bwrap', 'docker', 'podman', 'skopeo', 'umoci')}
            evidence['namespace_probes'] = []
            if evidence['tools']['unshare']:
                for options in (['--user', '--map-root-user'],
                                ['--user', '--map-root-user', '--mount', '--pid', '--net', '--ipc', '--uts', '--fork']):
                    evidence['namespace_probes'].append(probe([evidence['tools']['unshare'], *options, '/bin/true']))
            if not evidence['namespace_probes'] or any(p['exit_code'] != 0 for p in evidence['namespace_probes']):
                failures.append('Current account cannot create the namespaces required by the SWE sandbox')
            if args.sudo:
                evidence['sudo_identity'] = probe(['sudo', '-n', 'id'])
                if evidence['sudo_identity']['exit_code'] == 0:
                    security = probe(['sudo', '-n', 'cat', '/proc/self/status'])
                    evidence['sudo_security_status'] = [line for line in security['stdout'].splitlines()
                        if line.startswith(('Uid:', 'Gid:', 'CapEff:', 'CapBnd:', 'NoNewPrivs:', 'Seccomp:', 'Seccomp_filters:'))]
                    effective = next((line.split()[1] for line in evidence['sudo_security_status'] if line.startswith('CapEff:')), '0')
                    evidence['sudo_cap_sys_admin'] = bool(int(effective, 16) & (1 << 21))
                    evidence['sudo_security_profile'] = probe(['sudo', '-n', 'cat', '/proc/self/attr/current'])
                    evidence['sudo_namespace_probes'] = [
                        probe(['sudo', '-n', evidence['tools']['unshare'], *options, '/bin/true'])
                        for options in (['--user', '--map-root-user'],
                                        ['--user', '--map-root-user', '--mount', '--pid', '--net', '--ipc', '--uts', '--fork'])]
                    if any(p['exit_code'] != 0 for p in evidence['sudo_namespace_probes']):
                        failures.append('Sudo obtains root but namespace creation is still denied inside the current container')
                else:
                    failures.append('Noninteractive sudo was unavailable; no password requested or recorded')
            for name in ('/proc/self/attr/current', '/proc/sys/kernel/unprivileged_userns_clone', '/proc/sys/user/max_user_namespaces', '/etc/os-release'):
                path = Path(name)
                evidence[name] = path.read_text().strip() if path.exists() else None
            evidence['security_status'] = [line for line in Path('/proc/self/status').read_text().splitlines()
                                           if line.startswith(('NoNewPrivs:', 'Seccomp:', 'Seccomp_filters:', 'CapEff:'))]
            evidence['uid'] = os.getuid()
            required = ['/usr/bin/bwrap', '/usr/bin/python3.10',
                        str(ROOT / 'envs/swe-marshmallow-py310/bin/python'),
                        str(ROOT / 'outputs/data/swe-bench-lite/b0dde1093fe4-dev-v1/requests.jsonl'),
                        str(ROOT / 'outputs/data/swe-bench-repositories/marshmallow-b40a0f4e3382-v2/manifest.json')]
            evidence['required_development_paths'] = {p: Path(p).exists() for p in required}
            evidence['container_sockets'] = {p: Path(p).exists() for p in ('/var/run/docker.sock', '/run/podman/podman.sock')}
            if not all(evidence['required_development_paths'].values()):
                failures.append('Fixed development data, source, system Python and/or sandbox tool have not been deployed on this host')
            if not failures:
                code = 0
        except Exception as exc:
            error = {'type': type(exc).__name__, 'message': str(exc)}
            handle.write(json.dumps(error) + '\n')
        write(out / 'evidence.json', evidence)
        summary = {'run_tag': tag, 'run_type': 'smoke', 'check_passed': code == 0, 'exit_code': code,
                   'conclusion': 'prerequisites_present' if code == 0 else 'execution_environment_not_ready',
                   'failures': failures, 'error': error, 'finished_at': now(), 'evidence': 'evidence.json',
                   'model_calls': 0, 'official_swe_scoring': False, 'logs': run['logs'],
                   'limitation': 'This prerequisite probe does not load a model or execute a SWE task; security profile presence alone does not identify the specific rule causing EPERM.'}
        write(out / 'summary.json', summary)
        handle.write(json.dumps(summary, ensure_ascii=False) + '\n')
    with status.open('x') as handle:
        handle.write(f'exit_code={code}\nfinished_at={summary["finished_at"]}\n')
    (out / 'README.md').write_text('# SWE host prerequisite check\n\n'
        '[run.json](run.json) records the commands and resource scope; [evidence.json](evidence.json) records real namespace probes, installed tools and missing paths; '
        '[summary.json](summary.json) records readiness and actual exit status. Logs are linked from run.json. '
        'No model inference, task solving, downloads or official grading. Files are organized by diagnostic role; there are no subdirectories.\n')
    relative = out.relative_to(ROOT / 'outputs')
    with (ROOT / 'outputs/README.md').open('a') as index:
        index.write(f'\n### smoke: SWE host prerequisites `{tag}`\n\n'
                    f'CPU-only host readiness check, exit {code}; [run]({relative}/run.json), [summary]({relative}/summary.json), '
                    f'[evidence]({relative}/evidence.json), [log]({log.relative_to(ROOT / "outputs")}), [status]({status.relative_to(ROOT / "outputs")}).\n')
    print(json.dumps({'run_dir': str(out), 'exit_code': code, 'failures': failures}, ensure_ascii=False))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
