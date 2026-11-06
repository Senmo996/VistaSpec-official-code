#!/usr/bin/env python3
"""Install pinned MiniWoB and a local Chromium into an isolated CPU environment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write, append_once
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch

COMMIT = '33c3b4ddef8c6eb67c57a29663d844b1eda7e614'
CHROME = '156.0.8078.80'
SOURCE = ROOT / 'third_party/miniwob-plusplus'
ENV = ROOT / 'envs/miniwob'
BROWSER = ROOT / 'outputs/cache/miniwob' / CHROME


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, result = 1, None, {}
    try:
        if run.get('system_packages'):
            subprocess.run(['sudo', '-n', 'env', 'DEBIAN_FRONTEND=noninteractive', 'apt-get', 'install', '-y',
                '--no-install-recommends', *run['system_packages']], check=True)
        def fetch(kind):
            url = f'https://storage.googleapis.com/chrome-for-testing-public/{CHROME}/linux64/{kind}-linux64.zip'
            executable = BROWSER / (kind + '-linux64') / kind
            if executable.is_file():
                return dict(kind=kind, url=url, reused_path=str(executable), binary_sha256=digest(executable))
            path = Path(run['tmp_dir']) / (kind + '.zip')
            print('download ' + url, flush=True)
            if run.get('resume_run'):
                previous = json.loads((Path(run['resume_run']) / 'run.json').read_text())
                partial = Path(previous['tmp_dir']) / (kind + '.zip')
                if partial.exists():
                    shutil.copyfile(partial, path)
            subprocess.run(['aria2c', '--split=8', '--max-connection-per-server=8', '--min-split-size=1M',
                '--max-tries=3', '--retry-wait=5', '--connect-timeout=30', '--timeout=120',
                '--file-allocation=none', '--auto-file-renaming=false', '--allow-overwrite=false',
                '--continue=true', '--console-log-level=error', '--summary-interval=60',
                '--download-result=hide', '--dir', str(path.parent), '--out', path.name, url], check=True)
            with zipfile.ZipFile(path) as z:
                z.extractall(BROWSER)
                for item in z.infolist():
                    mode = item.external_attr >> 16
                    if mode and not item.is_dir():
                        (BROWSER / item.filename).chmod(mode & 0o777)
            return dict(kind=kind, url=url, size=path.stat().st_size, sha256=digest(path))
        def setup_python():
            if not SOURCE.exists():
                subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Farama-Foundation/miniwob-plusplus.git', str(SOURCE)], check=True)
            actual = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
            if actual != COMMIT:
                raise ValueError('MiniWoB source revision changed: ' + actual)
            if not (ENV / 'bin/python').exists():
                subprocess.run(['uv', 'venv', '--allow-existing', '--python', str(ROOT / 'envs/qwen-msd/bin/python'), str(ENV)], check=True)
            subprocess.run(['uv', 'pip', 'install', '--python', str(ENV / 'bin/python'), str(SOURCE)], check=True)
            packages = subprocess.check_output(['uv', 'pip', 'freeze', '--python', str(ENV / 'bin/python')], text=True)
            (out / 'results/packages.txt').write_text(packages)
            return dict(commit=actual, path=str(SOURCE), python=str(ENV / 'bin/python'))
        directory(ROOT / 'outputs/cache/miniwob', '# MiniWoB browser cache\n\nVersion directories hold pinned Chrome for Testing and its matching driver. Runtime profiles live in each run scratch directory. Rebuild via prepare_miniwob.py; package archives are retained with their acquisition run.')
        directory(BROWSER, '# Chrome for Testing ' + CHROME + '\n\nchrome-linux64 is the browser, chromedriver-linux64 is the matching Selenium driver. Upstream binaries are not edited. Source URLs and SHA-256 are recorded in the preparation run.')
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(fetch, kind) for kind in ('chrome', 'chromedriver')]
            source_future = pool.submit(setup_python)
            result['downloads'] = [f.result() for f in futures]
            result['source'] = source_future.result()
        chrome = BROWSER / 'chrome-linux64/chrome'
        result['chrome_version'] = subprocess.check_output([str(chrome), '--version'], text=True).strip()
        result['driver_version'] = subprocess.check_output([str(BROWSER / 'chromedriver-linux64/chromedriver'), '--version'], text=True).strip()
        write(out / 'results/environment.json', result, exclusive=True)
        code = 0
    except BaseException as exc:
        traceback.print_exc(); error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='smoke', state='completed' if code == 0 else 'failed',
        check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, **result))
    return code


def prepare(resume=None, system_libs=False):
    out, run = archive('smoke', 'miniwob-browser-environment', 'data')
    directory(out / 'results', '# Environment evidence\n\nPinned source/browser versions, package lock and acquisition hashes. No GPU inference or benchmark scores.')
    directory(ENV, '# MiniWoB CPU environment\n\nPython packages for Selenium, Gymnasium and screenshot handling, isolated from all inference environments. bin and lib are managed by uv. Setup: scripts/multimodal_transfer/prepare_miniwob.py.')
    run.update(purpose='Prepare pinned local MiniWoB webpages, isolated CPU environment and matching Chromium/driver before browser reachability checks.',
        resume_run=str(resume) if resume else None,
        system_packages=['libnspr4','libnss3','libatk1.0-0t64','libatk-bridge2.0-0t64','libcups2t64',
            'libxkbcommon0','libasound2t64','libcairo2','libpango-1.0-0','libxcomposite1','libxdamage1',
            'libxfixes3','libxrandr2','libatspi2.0-0t64','fonts-liberation'] if system_libs else [],
        source=dict(url='https://github.com/Farama-Foundation/miniwob-plusplus', commit=COMMIT), chrome_version=CHROME,
        budget=dict(gpus=0, maximum_download_bytes=500000000, wall_clock_limit=None),
        acceptance='All sources acquired; Python installation and browser/driver --version pass. Browser task reachability requires a separate smoke and is not inferred here.')
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    append_once(ROOT / 'envs/README.md', '- [miniwob/](miniwob/README.md): 独立CPU网页环境，Selenium＋Gymnasium；固定浏览器见 MiniWoB准备运行，真实页面加载需另行验收。')
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'execute']); p.add_argument('--run-dir', type=Path); p.add_argument('--resume-run', type=Path)
    p.add_argument('--install-system-libs', action='store_true')
    a = p.parse_args()
    raise SystemExit(prepare(a.resume_run, a.install_system_libs) if a.action == 'prepare' else execute(a.run_dir))
