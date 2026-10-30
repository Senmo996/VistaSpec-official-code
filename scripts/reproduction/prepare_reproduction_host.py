#!/usr/bin/env python3
"""Install host prerequisites in an archived, bounded setup operation."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction import bootstrap_reproduction as bootstrap


def install_python_tools():
    env = dict(os.environ, UV_CACHE_DIR=str(ROOT / 'outputs/cache/reproduction-uv'),
               UV_PYTHON_INSTALL_DIR=str(ROOT / 'envs/python'),
               UV_HTTP_RETRIES='0', UV_HTTP_TIMEOUT='60')
    direct = 'localhost,127.0.0.1,pypi.org,files.pythonhosted.org,releases.astral.sh,release-assets.githubusercontent.com'
    env.update(no_proxy=direct, NO_PROXY=direct)
    tools = ROOT / 'envs/repro-tools'
    if not (tools / 'bin/python').exists():
        bootstrap.run_command(['uv', 'venv', '--python', sys.executable, tools], env=env)
    bootstrap.run_command(['uv', 'pip', 'install', '--python', tools / 'bin/python',
                           'uv==0.13.5'], env=env, timeout=600)
    bootstrap.run_command([tools / 'bin/uv', 'python', 'install', '3.10'],
                          env=env, timeout=900)
    (tools / 'README.md').write_text('Isolated uv 0.13.5 installer. Use bin/uv; packages live in lib/.\n')
    (ROOT / 'envs/python/README.md').write_text('uv-managed Python interpreters for reproduction; Python 3.10 runs the CPU games.\n')
    print('Pinned uv and Python 3.10 installed.', flush=True)


def install_tmux():
    if shutil.which('tmux'):
        print('tmux already installed.', flush=True)
        return
    bootstrap.run_command(['sudo', '-n', 'apt-get', 'update'], timeout=600)
    bootstrap.run_command(['sudo', '-n', 'apt-get', 'install', '-y', '--no-install-recommends', 'tmux'], timeout=600)
    print('tmux installed.', flush=True)


def operation():
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(install_python_tools), executor.submit(install_tmux)]
        for future in futures:
            future.result()


if __name__ == '__main__':
    raise SystemExit(bootstrap.recorded_operation(ROOT, 'host-tools', operation))
