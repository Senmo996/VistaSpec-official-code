"""Select long OSWorld-Verified trajectories and fetch their screenshots for offline replay (no model calls).

prepare [--run-type smoke|formal] [--eval N] [--calibration M] [--extra-eval K] [--cdn-proxy]   archive a run and start it in tmux (CPU, network)
execute --run-dir DIR

OSWorld itself needs a virtual machine (KVM or Docker), which this machine lacks. The OSWorld team publishes the
recorded evaluation trajectories of many agents (Hugging Face dataset xlangai/ubuntu_osworld_verified_trajs, one
zip per agent and step limit); each task directory holds traj.jsonl (one line per executed action, naming the
screenshot taken after it) and the screenshots (1920x1080 PNG). We use the screenshot sequence only: the replayed
agent (scripts/method/rollout_agent.py --benchmark osworld) writes its own replies over these observations.

Selection: tasks of ZIP whose traj.jsonl has at least MIN_STEPS lines, ordered round-robin over the OSWorld domains
with a fixed seed, so small domains are represented; evaluation takes the first N of that order and calibration the
next M (disjoint); --extra-eval K appends the K tasks after the calibration ones to the evaluation list (ranks N..N+K-1), so
an earlier build's evaluation and calibration tasks stay unchanged. The order does not depend on N, M or K, so a smaller build
is a prefix of a larger one. Only the
needed zip members are read, by HTTP range requests on the pinned revision through hf-mirror.com without the proxy
(its CDN gives about 200 KB/s per connection direct, against 25 KB/s through the proxy; members are fetched in parallel); each is checked against the CRC-32 in the zip directory. Task
instructions come from evaluation_examples/examples/<domain>/<id>.json of the OSWorld repository at a pinned commit.
Raw files are cached under outputs/data/osworld/raw/ and shared by builds; each build writes its own derived version.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import struct
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal

REPO, REVISION = 'xlangai/ubuntu_osworld_verified_trajs', '5473c39e42a538a187a9b2c2b499db59d560fd8c'
ZIP = 'uitars15-7b-50step.zip'  # UI-TARS-1.5-7B, 50-step limit: 361 tasks, 124 with at least 45 screenshots
OSWORLD, OSWORLD_COMMIT = 'xlang-ai/OSWorld', '8903ebeb0efdf74331bd7dc37ed91ccbbff22317'
MIN_STEPS, MAX_STEPS, SEED = 45, 50, 20261110
THREADS = 48
DATA = ROOT / 'outputs/data/osworld'


DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # no proxy: resolves the mirror's signed link
# Opener for the file bytes behind the signed link. Until 2026-11-10 the mirror's CDN was faster direct; on 2026-11-12 the
# link pointed to cas-bridge.xethub.hf.co, 0.06 MB/s direct (most ranges timed out) against 0.69 MB/s through the proxy
# (16 parallel 1 MB ranges), so --cdn-proxy routes the bytes through the environment's proxy.
CDN = {'opener': DIRECT}
MIRROR = 'https://hf-mirror.com'
URL_LIFETIME = 2400  # seconds; the signed CDN link is valid for 3600


def fetch(url, start=None, end=None, attempts=10, opener=None):
    """GET (a byte range of) url; url may be a callable returning the current signed link."""
    for attempt in range(attempts):
        try:
            target = url() if callable(url) else url
            req = urllib.request.Request(target, headers={'Range': f'bytes={start}-{end}'} if start is not None else {})
            with (opener or urllib.request.build_opener()).open(req, timeout=120) as r:
                data = r.read()
            if start is not None and len(data) != end - start + 1:
                raise IOError(f'short read {len(data)} of {end - start + 1}')
            return data
        except Exception as exc:
            if attempt == attempts - 1:
                raise
            if callable(url) and getattr(exc, 'code', None) == 403:
                url(refresh=True)
            time.sleep(5 * min(attempt + 1, 6))


class RemoteZip(io.RawIOBase):
    """Seekable view of a remote file; the tail (central directory) is fetched once, other reads by range."""

    def __init__(self, url, tail=2 << 20):
        self.source, self.signed, self.signed_at = url, None, 0
        self.lock, self.size = threading.Lock(), None
        self.link()
        self.tail_start = max(0, self.size - tail)
        self.tail = self.get(self.tail_start, self.size - 1)
        self.pos = 0

    def link(self, refresh=False):
        """Signed CDN link behind the mirror, resolved without the proxy and renewed before it expires.
        Resolved by a one-byte GET (the signature covers GET only), whose Content-Range also gives the size."""
        with self.lock:
            if refresh or self.signed is None or time.time() - self.signed_at > URL_LIFETIME:
                req = urllib.request.Request(self.source, headers={'Range': 'bytes=0-0'})
                with DIRECT.open(req, timeout=120) as r:
                    self.signed, self.signed_at = r.geturl(), time.time()
                    self.size = int(r.headers['Content-Range'].rsplit('/', 1)[1])
            return self.signed

    def get(self, start, end, chunk=1 << 20):
        """Bytes start..end; long ranges in parallel 1 MB chunks (single connections vary from 10 to 300 KB/s)."""
        if end - start < 2 * chunk:
            return fetch(self.link, start, end, opener=CDN['opener'])
        bounds = [(a, min(a + chunk, end + 1) - 1) for a in range(start, end + 1, chunk)]
        with ThreadPoolExecutor(16) as pool:
            return b''.join(pool.map(lambda b: fetch(self.link, *b, opener=CDN['opener']), bounds))

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        if self.pos >= self.tail_start:
            data = self.tail[self.pos - self.tail_start:self.pos - self.tail_start + n]
        else:
            data = self.get(self.pos, self.pos + n - 1)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)

    def member(self, info):
        """Bytes of one zip member by two range requests (local header, then data), CRC-checked."""
        head = self.get(info.header_offset, info.header_offset + 29)
        if head[:4] != b'PK\x03\x04':
            raise ValueError('bad local header for ' + info.filename)
        name_len, extra_len = struct.unpack('<HH', head[26:30])
        start = info.header_offset + 30 + name_len + extra_len
        raw = self.get(start, start + info.compress_size - 1) if info.compress_size else b''
        data = raw if info.compress_type == zipfile.ZIP_STORED else zlib.decompressobj(-15).decompress(raw)
        if zlib.crc32(data) != info.CRC or len(data) != info.file_size:
            raise ValueError('CRC mismatch for ' + info.filename)
        return data


def cached(remote, info, dest):
    """Fetch a member into the raw cache unless a CRC-valid copy is already there."""
    if dest.exists() and dest.stat().st_size == info.file_size and zlib.crc32(dest.read_bytes()) == info.CRC:
        return 'local'
    data = remote.member(info)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + '.part')
    tmp.write_bytes(data)
    tmp.rename(dest)
    return 'remote'


def order_tasks(tasks):
    rng = random.Random(SEED)
    by_domain = {}
    for t in sorted(tasks, key=lambda t: (t['domain'], t['task_id'])):
        by_domain.setdefault(t['domain'], []).append(t)
    for v in by_domain.values():
        rng.shuffle(v)
    order = []
    while any(by_domain.values()):
        for d in sorted(by_domain):
            if by_domain[d]:
                order.append(by_domain[d].pop())
    return order


def build(out, run):
    remote = RemoteZip(f'{MIRROR}/datasets/{REPO}/resolve/{REVISION}/{ZIP}')
    z = zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 16))
    infos = {i.filename: i for i in z.infolist()}
    raw = directory(DATA / 'raw', '# raw\n\nUnmodified source files shared by all builds: '
                    f'`{Path(ZIP).stem}/` holds members of {REPO}@{REVISION[:12]} {ZIP} at their zip paths '
                    '(CRC-checked); `osworld-examples/<commit>/` holds the task JSON files of the OSWorld repository.')
    zroot = raw / Path(ZIP).stem
    pngs = {}
    for name in infos:
        if name.endswith('.png') and name.count('/') == 2:
            pngs.setdefault(name.rsplit('/', 1)[0], set()).add(name.rsplit('/', 1)[1])
    candidates = sorted(d for d, s in pngs.items() if len(s) >= MIN_STEPS and d + '/traj.jsonl' in infos)
    write(out / 'results' / 'live.json', dict(at=now(), stage='trajectories', candidates=len(candidates)))
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(lambda d: cached(remote, infos[d + '/traj.jsonl'], zroot / d / 'traj.jsonl'), candidates))
    tasks = []
    for d in candidates:
        lines = [json.loads(l) for l in (zroot / d / 'traj.jsonl').open() if l.strip()]
        shots = [l.get('screenshot_file') for l in lines]
        if len(lines) >= MIN_STEPS and all(s and s in pngs[d] for s in shots[:MAX_STEPS]):
            domain, task_id = d.split('/')
            tasks.append(dict(domain=domain, task_id=task_id, source_lines=len(lines), shots=shots[:MAX_STEPS]))
    # Tasks are taken in order; one whose task JSON is missing at the pinned OSWorld commit (removed or renamed since
    # the recording) is skipped and listed, so every build skips the same tasks and smaller builds stay prefixes.
    examples = raw / 'osworld-examples' / OSWORLD_COMMIT
    order, kept, missing_instruction = order_tasks(tasks), [], []
    for t in order:
        if len(kept) == run['eval'] + run['calibration'] + run.get('extra_eval', 0):
            break
        dest = examples / t['domain'] / (t['task_id'] + '.json')
        if not dest.exists():
            try:
                data = fetch(f'https://raw.githubusercontent.com/{OSWORLD}/{OSWORLD_COMMIT}/evaluation_examples/examples/'
                             f'{t["domain"]}/{t["task_id"]}.json', attempts=3)
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
                missing_instruction.append(f'{t["domain"]}/{t["task_id"]}')
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        t['instruction'] = json.loads(dest.read_text())['instruction']
        kept.append(t)
    n_cal_end = run['eval'] + run['calibration']
    if len(kept) < n_cal_end + run.get('extra_eval', 0):
        raise ValueError(f'Only {len(kept)} eligible tasks with instructions')
    evaluation, calibration = kept[:run['eval']] + kept[n_cal_end:], kept[run['eval']:n_cal_end]
    chosen = evaluation + calibration
    for t in chosen:
        result = f'{t["domain"]}/{t["task_id"]}/result.txt'
        if result in infos:
            cached(remote, infos[result], zroot / result)
            t['source_reward'] = float((zroot / result).read_text().strip() or 'nan')
    members = [f'{t["domain"]}/{t["task_id"]}/{s}' for t in chosen for s in t['shots']]
    counts = {}
    with ThreadPoolExecutor(THREADS) as pool:  # in selection order, so the first tasks complete first
        for i, how in enumerate(pool.map(lambda m: cached(remote, infos[m], zroot / m), members)):
            counts[how] = counts.get(how, 0) + 1
            if i % 50 == 0:
                write(out / 'results' / 'live.json', dict(at=now(), stage='screenshots', done=i, total=len(members), **counts))
    version = directory(DATA / 'derived' / run['version'], f'# {run["version"]}\n\nOSWorld-Verified replay selection built by '
                        f'[build_osworld.py](../../../../../scripts/method/build_osworld.py) in run {out.name}: '
                        '[selection.json](selection.json) lists evaluation and calibration tasks in order, with the instruction and '
                        'the screenshot path of every step (observation after each recorded action). Images stay in ../../raw/.')
    def entry(rank, t, split):
        return dict(rank=rank, split=split, task_id=f'osworld-{t["task_id"]}', osworld_id=t['task_id'], domain=t['domain'],
                    game=t['domain'], instruction=t['instruction'], source_lines=t['source_lines'], source_reward=t.get('source_reward'),
                    steps=[str((zroot / t['domain'] / t['task_id'] / s).relative_to(ROOT)) for s in t['shots']])
    selection = dict(repo=REPO, revision=REVISION, zip=ZIP, osworld_commit=OSWORLD_COMMIT, min_steps=MIN_STEPS, max_steps=MAX_STEPS,
                     seed=SEED, eligible=len(order), skipped_missing_instruction=missing_instruction, built_by=out.name, built_at=now(),
                     evaluation=[entry(i, t, 'evaluation') for i, t in enumerate(evaluation)],
                     calibration=[entry(i, t, 'calibration') for i, t in enumerate(calibration)])
    write(version / 'selection.json', selection, exclusive=True)
    return dict(eligible=len(order), skipped_missing_instruction=missing_instruction, screenshots=len(members), fetched=counts, selection=str((version / 'selection.json').relative_to(ROOT)),
                domains=sorted({t['domain'] for t in chosen}), steps=[len(t['shots']) for t in chosen])


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, result = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        if run.get('cdn_proxy'):
            CDN['opener'] = urllib.request.build_opener()  # proxy from the environment
        result = build(out, run)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, **result))
    print(json.dumps(result, indent=1))
    return code


def prepare(run_type, n_eval, n_cal, n_extra=0, cdn_proxy=False):
    directory(DATA, '# osworld\n\nOffline replay data from the OSWorld-Verified recorded trajectories (OSWorld itself needs a VM, '
              'which this machine lacks). `raw/` caches the unmodified source files, `derived/<version>/selection.json` '
              'holds each build\'s task selection. Built by scripts/method/build_osworld.py; rollouts over these '
              'screenshots by scripts/method/rollout_agent.py --benchmark osworld.')
    directory(DATA / 'derived', '# derived\n\nOne directory per build (selection.json); smoke builds are prefixes of the same order.')
    out, run = archive(run_type, 'build-osworld', 'data')
    directory(out / 'results', '# results\n\nlive.json tracks the download; the selection lives in outputs/data/osworld/derived/.')
    extra = f' plus {n_extra} further evaluation tasks after the calibration ones' if n_extra else ''
    run.update(purpose=f'Select {n_eval} evaluation and {n_cal} calibration OSWorld-Verified trajectories{extra} (at least {MIN_STEPS} recorded steps, '
               f'first {MAX_STEPS} used) and fetch their screenshots for offline replay.',
               eval=n_eval, calibration=n_cal, extra_eval=n_extra, cdn_proxy=cdn_proxy,
               version=f'{run_type}-{Path(ZIP).stem}-min{MIN_STEPS}-seed{SEED}-e{n_eval}c{n_cal}' + (f'x{n_extra}' if n_extra else ''),
               source=dict(repo=REPO, revision=REVISION, zip=ZIP, osworld=OSWORLD, osworld_commit=OSWORLD_COMMIT),
               budget=dict(gpu_count=0, threads=THREADS, download_mb=f'about {1.4 * MAX_STEPS * (n_eval + n_cal + n_extra):.0f}', wall_clock_limit=None),
               source_hashes={str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))})
    seal(out, run, [str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug', 'formal'], default='formal')
    parser.add_argument('--eval', type=int, default=36)
    parser.add_argument('--calibration', type=int, default=12)
    parser.add_argument('--extra-eval', type=int, default=0, help='evaluation tasks appended after the calibration ones')
    parser.add_argument('--cdn-proxy', action='store_true', help='fetch the file bytes through the proxy (link still resolved direct)')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.eval, args.calibration, args.extra_eval, args.cdn_proxy) if args.action == 'prepare' else execute(args.run_dir))
