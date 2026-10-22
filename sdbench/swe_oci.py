"""Bounded official SWE OCI preparation, independent of model and grading code.

Registry HEAD pins do not fetch manifests. Only a selected image is fetched by
digest, copied by skopeo, verified and unpacked by rootless umoci. Rootfs identity
and execution isolation remain the responsibility of the caller's sandbox.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

GIB = 1024 ** 3
OCI_IMAGE_TYPE = 'application/vnd.oci.image.manifest.v1+json'
CONFIG_TYPE = 'application/vnd.oci.image.config.v1+json'
LAYER_TYPE = 'application/vnd.oci.image.layer.v1.tar+gzip'
IMAGE_TYPES = ('application/vnd.docker.distribution.manifest.v2+json', OCI_IMAGE_TYPE)
INDEX_TYPES = ('application/vnd.docker.distribution.manifest.list.v2+json',
               'application/vnd.oci.image.index.v1+json')
ACCEPT = ', '.join(IMAGE_TYPES + INDEX_TYPES)
TASK_KEYS = {'instance_id', 'repo', 'base_commit', 'version', 'image', 'environment_setup_commit'}
DIGEST_RE = re.compile(r'sha256:[0-9a-f]{64}\Z')
TAG_RE = re.compile(r'[a-z0-9][a-z0-9_.-]{0,127}\Z')
PACKAGES = (
    {'name': 'umoci', 'url': 'https://archive.ubuntu.com/ubuntu/pool/universe/u/umoci/umoci_0.4.7+ds-2ubuntu0.1_amd64.deb',
     'sha256': 'fbb7fd5d79c63aea0a3d9645e484da54156fb8f1ee27792b766a2c8dae0b6e4e', 'size': 1816086},
    {'name': 'skopeo', 'url': 'https://archive.ubuntu.com/ubuntu/pool/universe/s/skopeo/skopeo_1.4.1+ds1-1ubuntu0.1_amd64.deb',
     'sha256': '852cbbd09a341929d3472c02ce10367bfb534009053958c24dd2bc3799325f39', 'size': 5089722},
)


def now():
    return datetime.now().astimezone().isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    temporary.replace(path)


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'preparation already active: {path}') from None
        yield


class Budget:
    def __init__(self, *, seconds=1800, metadata_bytes=20*1024**2,
                 package_bytes=30*1024**2, layer_bytes=4*GIB,
                 cache_bytes=20*GIB, min_free_bytes=100*GIB):
        self.deadline = time.monotonic() + seconds
        self.limits = {'metadata': metadata_bytes, 'package': package_bytes, 'layer': layer_bytes}
        self.used = dict.fromkeys(self.limits, 0)
        self.cache_bytes = cache_bytes
        self.min_free_bytes = min_free_bytes
        self._lock = threading.Lock()

    def remaining(self):
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError('preparation deadline exhausted')
        return seconds

    def charge(self, kind, size):
        with self._lock:
            if size < 0: raise ValueError('negative budget charge')
            # Called after bytes are returned by the I/O API: even a failed
            # over-budget charge must preserve the amount already consumed.
            self.used[kind] += size
            if self.used[kind] > self.limits[kind]:
                raise RuntimeError(f'{kind} byte budget exhausted')

    def check_disk(self, cache):
        self.remaining()
        if shutil.disk_usage(cache).free < self.min_free_bytes:
            raise RuntimeError('minimum free disk reserve reached')
        size = tree_size(cache)
        if size > self.cache_bytes:
            raise RuntimeError('cache and unpacked size budget exceeded')
        return size


def tree_size(path):
    total = 0
    for directory, dirs, files in os.walk(path, followlinks=False):
        for name in files:
            file = Path(directory) / name
            try:
                if not file.is_symlink(): total += file.stat().st_size
            except FileNotFoundError:
                pass  # A tool may atomically rename its own temporary file.
    return total


def validate_task(task):
    if set(task) - TASK_KEYS:
        raise ValueError('only environment metadata fields are accepted')
    if not TAG_RE.fullmatch(task.get('instance_id', '')):
        raise ValueError('unsafe instance id')
    if not re.fullmatch(r'[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+', task.get('repo', '')):
        raise ValueError('invalid repository')
    if not re.fullmatch(r'[0-9a-f]{40}', task.get('base_commit', '')):
        raise ValueError('base commit must be immutable')
    expected = 'swebench/sweb.eval.x86_64.' + task['instance_id'].replace('__', '_1776_') + ':latest'
    if task.get('image') != expected:
        raise ValueError('image must match official SWE x86_64 task image')
    return dict(task)


def oci_tag(instance_id):
    """Stable transport name; skopeo 1.4 rejects task IDs containing '__'."""
    if not TAG_RE.fullmatch(instance_id): raise ValueError('unsafe instance id')
    return 'task-' + hashlib.sha256(instance_id.encode('utf-8')).hexdigest()


def pin_from_headers(task, headers):
    validate_task(task)
    digest = headers.get('Docker-Content-Digest', '')
    media_type = headers.get('Content-Type', '').split(';')[0]
    if not DIGEST_RE.fullmatch(digest):
        raise ValueError('registry HEAD did not return a valid sha256 digest')
    if media_type not in IMAGE_TYPES + INDEX_TYPES:
        raise ValueError('unsupported registry manifest mediaType')
    repository = task['image'].split(':')[0]
    return {**task, 'source_image': task['image'], 'source_digest': digest,
            'source_reference': f'docker.io/{repository}@{digest}',
            'source_media_type': media_type, 'pinned_at': now(), 'pin_method': 'HEAD',
            'status': 'pinned_not_downloaded'}


def decode_manifest(raw, digest):
    if not DIGEST_RE.fullmatch(digest) or 'sha256:' + hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('source manifest digest mismatch')
    return json.loads(raw)


def validate_platform(config):
    if config.get('os') != 'linux' or config.get('architecture') != 'amd64':
        raise ValueError('image must be linux/amd64')


class Registry:
    def __init__(self, budget, *, opener=urllib.request.urlopen):
        self.budget, self.opener = budget, opener
        self.tokens = {}
        self._request_lock = threading.Lock()

    def request(self, url, *, method='GET', headers=None):
        # Serialize complete metadata transactions so checking and consuming the
        # shared read allowance cannot race between two pin workers.
        with self._request_lock:
            return self._request(url, method=method, headers=headers)

    def _request(self, url, *, method='GET', headers=None):
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, method=method, headers=headers or {})
                with self.opener(req, timeout=min(30, self.budget.remaining())) as response:
                    # Header bytes count even for HEAD; bodies are bounded before reading.
                    self.budget.charge('metadata', sum(len(str(k))+len(str(v))+4 for k,v in response.headers.items()))
                    raw = b''
                    if method != 'HEAD':
                        available = self.budget.limits['metadata'] - self.budget.used['metadata']
                        length = response.headers.get('Content-Length')
                        length = int(length) if length is not None else None
                        if length is not None and (length < 0 or length > min(2*1024**2,available)):
                            raise RuntimeError('metadata Content-Length exceeds remaining allowance')
                        chunks = []
                        total = 0
                        while length is None or total < length:
                            self.budget.remaining()
                            available = self.budget.limits['metadata'] - self.budget.used['metadata']
                            allowance = min(65536,available,2*1024**2-total)
                            if length is not None: allowance=min(allowance,length-total)
                            if allowance <= 0:
                                raise RuntimeError('metadata byte allowance exhausted; response closed')
                            # read1 returns one available chunk, retaining accounting
                            # if the next read times out or the stream later fails.
                            chunk = response.read1(allowance)
                            self.budget.charge('metadata',len(chunk))
                            if not chunk:
                                if length is not None and total != length:
                                    raise urllib.error.URLError('incomplete metadata response')
                                break
                            chunks.append(chunk)
                            total += len(chunk)
                        raw=b''.join(chunks)
                    return dict(response.headers), raw
            except urllib.error.HTTPError as error:
                if attempt or error.code not in (408, 429, 500, 502, 503, 504): raise
            except (urllib.error.URLError, TimeoutError):
                if attempt: raise
            time.sleep(min(1, self.budget.remaining()))
        raise RuntimeError('request attempts exhausted')

    def headers(self, repository):
        if repository not in self.tokens:
            query = urllib.parse.urlencode({'service':'registry.docker.io', 'scope':f'repository:{repository}:pull'})
            _, data = self.request('https://auth.docker.io/token?' + query)
            self.tokens[repository] = json.loads(data)['token']
        return {'Authorization':'Bearer '+self.tokens[repository], 'Accept': ACCEPT}

    def pin(self, task):
        validate_task(task)
        repository, tag = task['image'].split(':')
        headers, _ = self.request(f'https://registry-1.docker.io/v2/{repository}/manifests/{tag}',
                                  method='HEAD', headers=self.headers(repository))
        # urllib's HTTPMessage keys are case insensitive; a plain dict is not.
        normalized = {key.lower():value for key,value in headers.items()}
        return pin_from_headers(task, {'Docker-Content-Digest':normalized.get('docker-content-digest',''),
                                      'Content-Type':normalized.get('content-type','')})

    def manifest(self, pin):
        repository = pin['source_image'].split(':')[0]
        digest = pin['source_digest']
        _, raw = self.request(f'https://registry-1.docker.io/v2/{repository}/manifests/{digest}',
                              headers=self.headers(repository))
        manifest = decode_manifest(raw, digest)
        if 'manifests' in manifest:
            candidates = [x for x in manifest['manifests'] if x.get('platform', {}).get('os') == 'linux'
                          and x.get('platform', {}).get('architecture') == 'amd64']
            if len(candidates) != 1: raise ValueError('ambiguous linux/amd64 index')
            digest = candidates[0]['digest']
            _, child = self.request(f'https://registry-1.docker.io/v2/{repository}/manifests/{digest}',
                                    headers=self.headers(repository))
            manifest = decode_manifest(child, digest)
            return manifest, {'source_index_hex':raw.hex(), 'source_manifest_hex':child.hex(),
                              'selected_manifest_digest':digest}
        return manifest, {'source_manifest_hex':raw.hex(), 'selected_manifest_digest':digest}

    def config(self, pin, descriptor, *, with_raw=False):
        repository = pin['source_image'].split(':')[0]
        digest = descriptor['digest']
        if not DIGEST_RE.fullmatch(digest): raise ValueError('invalid config digest')
        _, raw = self.request(f'https://registry-1.docker.io/v2/{repository}/blobs/{digest}',
                              headers=self.headers(repository))
        if len(raw) != descriptor['size']: raise ValueError('source config size mismatch')
        config = decode_manifest(raw,digest)
        validate_platform(config)
        return (config, raw.hex()) if with_raw else config


def download_verified(url, target, checksum, expected_size, budget, kind, *, opener=urllib.request.urlopen):
    """Resume a small pinned tool package; incomplete bytes are never executable."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.is_symlink() or target.stat().st_size != expected_size or sha256(target) != checksum:
            raise ValueError('cached package checksum mismatch')
        return target
    partial = target.with_name(target.name + '.part')
    if partial.is_symlink(): raise ValueError('partial package must not be a symlink')
    for attempt in range(2):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > expected_size: raise ValueError('oversized partial package')
        if offset == expected_size:
            if sha256(partial) != checksum: raise ValueError('partial package checksum mismatch')
            partial.rename(target); return target
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        try:
            req = urllib.request.Request(url, headers=headers)
            with opener(req, timeout=min(30, budget.remaining())) as response:
                if offset:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {offset}-{expected_size-1}/{expected_size}':
                        raise ValueError('invalid resumed Content-Range')
                elif response.status != 200:
                    raise ValueError('unexpected package response')
                with partial.open('ab' if partial.exists() else 'xb') as stream:
                    while offset < expected_size:
                        budget.remaining()
                        data = response.read(min(65536, expected_size - offset))
                        if not data: raise urllib.error.URLError('incomplete package')
                        budget.charge(kind, len(data)); stream.write(data); offset += len(data)
                if response.read(1): raise ValueError('package exceeded declared size')
            if sha256(partial) != checksum: raise ValueError('package checksum mismatch')
            partial.rename(target); return target
        except (urllib.error.URLError, TimeoutError):
            if attempt: raise
    raise RuntimeError('package attempts exhausted')


def _read_blob(layout, descriptor, *, parse=False):
    digest = descriptor['digest']
    if not DIGEST_RE.fullmatch(digest): raise ValueError('unsafe blob digest')
    path = Path(layout)/'blobs/sha256'/digest.split(':')[1]
    if path.is_symlink() or path.resolve() != path.absolute(): raise ValueError('blob symlink rejected')
    if not path.is_file() or path.stat().st_size != descriptor['size'] or 'sha256:'+sha256(path) != digest:
        raise ValueError('OCI blob missing, size changed or checksum mismatch')
    return json.loads(path.read_bytes()) if parse else None


def verify_layout(layout, tag):
    layout = Path(layout).absolute()
    if layout.resolve() != layout: raise ValueError('OCI layout must be a real directory')
    index = json.loads((layout/'index.json').read_text())
    descriptors = [d for d in index['manifests'] if d.get('annotations',{}).get('org.opencontainers.image.ref.name') == tag]
    if len(descriptors) != 1: raise ValueError('OCI tag missing or ambiguous')
    desc = descriptors[0]
    manifest = _read_blob(layout, desc, parse=True)
    # OCI image-spec v1.0 permits an omitted body mediaType; its descriptor
    # remains mandatory. skopeo 1.4 produces this valid form when converting.
    if (desc.get('mediaType') not in IMAGE_TYPES or manifest.get('schemaVersion') != 2
            or ('mediaType' in manifest and manifest['mediaType'] != desc['mediaType'])):
        raise ValueError('invalid local OCI image manifest')
    config = _read_blob(layout, manifest['config'], parse=True)
    validate_platform(config)
    for layer in manifest['layers']: _read_blob(layout, layer)
    return {'manifest_digest':desc['digest'], 'manifest':manifest, 'config':config,
            'compressed_layer_bytes':sum(d['size'] for d in manifest['layers'])}


def add_to_index(layout, descriptor):
    """Metadata helper: caller must hold the shared layout lock."""
    path = Path(layout)/'index.json'
    index = json.loads(path.read_text()) if path.exists() else {'schemaVersion':2,'manifests':[]}
    tag = descriptor['annotations']['org.opencontainers.image.ref.name']
    existing = [d for d in index['manifests'] if d.get('annotations',{}).get('org.opencontainers.image.ref.name') == tag]
    if existing:
        if len(existing) != 1 or existing[0]['digest'] != descriptor['digest']:
            raise ValueError('refusing to rebind a pinned OCI tag')
        return
    index['manifests'].append(descriptor)
    write_json(path,index)


def unpack_command(umoci, layout, tag, bundle):
    if not TAG_RE.fullmatch(tag): raise ValueError('unsafe tag')
    if Path(bundle).exists() or Path(bundle).is_symlink(): raise FileExistsError(bundle)
    return [str(umoci),'unpack','--rootless','--image',f'{layout}:{tag}',str(bundle)]


def validate_rootfs(bundle):
    rootfs = Path(bundle)/'rootfs'
    if rootfs.resolve() != rootfs.absolute() or not rootfs.is_dir():
        raise ValueError('rootfs must be a real directory in the expected bundle')
    for name in ('testbed','opt/miniconda3'):
        path = rootfs/name
        if not path.is_dir() or not path.resolve().is_relative_to(rootfs):
            raise ValueError('expected official rootfs directory absent or escaping')
    return rootfs


def verify_source_record(pin, source):
    """Bind a selected amd64 manifest to the original immutable registry pin."""
    for key in ('instance_id','repo','base_commit','source_image','source_digest','source_reference'):
        if source['pin'].get(key) != pin.get(key): raise ValueError('cached source identity changed')
    selected = source['selected_manifest_digest']
    manifest = decode_manifest(bytes.fromhex(source['source_manifest_hex']),selected)
    if 'source_index_hex' in source:
        index = decode_manifest(bytes.fromhex(source['source_index_hex']),pin['source_digest'])
        candidates = [d for d in index['manifests'] if d.get('platform',{}).get('os')=='linux'
                      and d.get('platform',{}).get('architecture')=='amd64']
        if len(candidates)!=1 or candidates[0]['digest']!=selected:
            raise ValueError('selected source is not the pinned linux/amd64 manifest')
    elif selected != pin['source_digest']:
        raise ValueError('selected source digest differs from pinned single-platform manifest')
    if manifest != source['source_manifest']: raise ValueError('cached source manifest changed')
    return manifest


def verify_same_content(source_manifest, local_manifest, *, source_config_hex=None, local_config=None):
    if ([(d['digest'], d['size']) for d in local_manifest['layers']]
            != [(d['digest'], d['size']) for d in source_manifest['layers']]):
        raise ValueError('OCI content does not match pinned source manifest')
    source_desc, local_desc = source_manifest['config'], local_manifest['config']
    if source_desc['digest'] == local_desc['digest']:
        if source_desc['size'] != local_desc['size']:
            raise ValueError('OCI config size differs from pinned source')
        return
    if (source_desc.get('mediaType') != 'application/vnd.docker.container.image.v1+json'
            or local_desc.get('mediaType') != CONFIG_TYPE
            or source_config_hex is None or local_config is None):
        raise ValueError('OCI config conversion lacks pinned source proof')
    raw = bytes.fromhex(source_config_hex)
    if len(raw) != source_desc['size']:
        raise ValueError('source config size mismatch')
    source = decode_manifest(raw, source_desc['digest'])
    # skopeo converts Docker Schema2 config through the OCI v1 Image struct.
    # Retain every OCI field and omit only fields encoded with Go omitempty;
    # Docker container metadata does not belong to the OCI runtime config.
    def optional_fields(value, fields):
        return {key:value[key] for key in fields if key in value
                and value[key] not in (None, '', False, [], {})}
    projected = optional_fields(source, ('created','author'))
    projected.update({key:source[key] for key in ('architecture','os','rootfs')})
    runtime = optional_fields(source.get('config') or {},
        ('User','ExposedPorts','Env','Entrypoint','Cmd','Volumes','WorkingDir','Labels','StopSignal'))
    if runtime: projected['config'] = runtime
    # OCI's struct-valued config is serialized even when it is empty.
    else: projected['config'] = {}
    history = source.get('history')
    if history:
        projected['history'] = [optional_fields(entry,
            ('created','created_by','author','comment','empty_layer')) for entry in history]
    if projected != local_config:
        raise ValueError('converted OCI config differs from pinned source semantics')


_CANCEL_SIGNALS = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM}


def poll_uninterrupted(process):
    # CPython 3.10 acquires _waitpid_lock before entering its finally block.
    # An asynchronous exception in that gap leaks the lock. Delay cancellation
    # only for this nonblocking operation, never across process creation.
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, _CANCEL_SIGNALS)
    try:
        return process.poll()
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def run_checked(argv, budget, *, cache, env=None):
    """Run one child group; deadline/disk failures terminate all descendants."""
    budget.check_disk(cache)
    print(json.dumps({'event':'command','time':now(),'argv':list(map(str,argv))}),flush=True)
    process = subprocess.Popen(list(map(str,argv)), env=env, start_new_session=True)
    try:
        next_disk_check = time.monotonic() + 3
        while poll_uninterrupted(process) is None:
            time.sleep(min(.2,budget.remaining()))
            if time.monotonic() >= next_disk_check:
                budget.check_disk(cache)
                next_disk_check = time.monotonic() + 3
        if process.returncode: raise subprocess.CalledProcessError(process.returncode,argv)
        budget.check_disk(cache)
    finally:
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, _CANCEL_SIGNALS)
        try:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                if poll_uninterrupted(process) is not None:
                    break
                try: os.killpg(process.pid,sig)
                except ProcessLookupError: pass
                deadline=time.monotonic()+3
                while poll_uninterrupted(process) is None and time.monotonic()<deadline:
                    time.sleep(.05)
            if poll_uninterrupted(process) is None:
                raise RuntimeError('tool process did not exit after bounded SIGKILL cleanup')
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def install_tools(directory, budget):
    directory = Path(directory).absolute()
    directory.mkdir(parents=True, exist_ok=True)
    with lock(directory/'install.lock'):
        marker = directory/'tools.json'
        if marker.exists():
            record = json.loads(marker.read_text())
            for name, checksum in record['binary_sha256'].items():
                if sha256(directory/'usr/bin'/name) != checksum: raise ValueError('tool binary changed')
            return record
        for package in PACKAGES:
            path = download_verified(package['url'],directory/'packages'/Path(package['url']).name,
                                     package['sha256'],package['size'],budget,'package')
            run_checked(['/usr/bin/dpkg-deb','-x',path,directory],budget,cache=directory)
        # No implicit host policy or container credentials are used by copies.
        write_json(directory/'policy.json',{'default':[{'type':'reject'}], 'transports':{
            'docker':{'docker.io/swebench':[{'type':'insecureAcceptAnything'}]}}})
        (directory/'registries.conf').write_text('[registries.search]\nregistries = ["docker.io"]\n')
        versions = {}
        for name in ('umoci','skopeo'):
            versions[name] = subprocess.check_output([directory/'usr/bin'/name,'--version'],
                                                     text=True,timeout=min(30,budget.remaining())).strip()
        record = {'installed_at':now(),'packages':list(PACKAGES),'versions':versions,
                  'binary_sha256':{name:sha256(directory/'usr/bin'/name) for name in versions}}
        write_json(marker,record)
        return record


def prepare_environment(pin, cache, tools, registry, budget, *, max_bundles=2):
    """Return rootfs provenance; never claim identity or task tests passed."""
    cache, tools = Path(cache).absolute(), Path(tools).absolute()
    cache.mkdir(parents=True,exist_ok=True)
    task = {k:v for k,v in pin.items() if k in TASK_KEYS}
    validate_task(task)
    if pin['source_reference'] != 'docker.io/'+task['image'].split(':')[0]+'@'+pin['source_digest']:
        raise ValueError('pin source reference mismatch')
    instance_id = task['instance_id']
    tag = oci_tag(instance_id)
    layout, bundles = cache/'oci', cache/'bundles'
    bundles.mkdir(exist_ok=True)
    bundle = bundles/instance_id
    receipt = cache/'receipts'/f'{instance_id}.json'
    with lock(cache/'prepare.lock'):
        if bundle.exists():
            if not receipt.exists(): raise RuntimeError('incomplete bundle retained; use a new cache version')
            record = json.loads(receipt.read_text())
            required = {'status':'unpacked_identity_pending','bundle':str(bundle),'rootfs':str(bundle/'rootfs'),
                        'oci_layout':str(layout),'oci_tag':tag,'source_record':str(cache/'sources'/f'{instance_id}.json')}
            required.update({key:pin[key] for key in ('instance_id','repo','base_commit','source_digest','source_reference')})
            if any(record.get(key) != value for key,value in required.items()):
                raise ValueError('cached receipt identity, status or paths changed')
            verified = verify_layout(layout,tag)
            if record.get('oci_manifest_digest') != verified['manifest_digest']:
                raise ValueError('cached OCI manifest digest differs from receipt')
            source = json.loads((cache/'sources'/f'{instance_id}.json').read_text())
            manifest = verify_source_record(pin,source)
            if record.get('selected_manifest_digest') != source['selected_manifest_digest']:
                raise ValueError('cached selected source digest changed')
            verify_same_content(manifest,verified['manifest'],
                                source_config_hex=source.get('source_config_hex'),local_config=verified['config'])
            validate_rootfs(bundle)
            return record
        if len([p for p in bundles.iterdir() if p.is_dir()]) >= max_bundles:
            raise RuntimeError('unpacked cache capacity reached; no automatic eviction')
        manifest, provenance = registry.manifest(pin)
        for d in [manifest['config'], *manifest['layers']]:
            if not DIGEST_RE.fullmatch(d['digest']) or not isinstance(d['size'],int) or d['size'] < 0:
                raise ValueError('invalid source descriptor')
        # Platform must be established from the tiny, digest-verified config
        # before skopeo is allowed to transfer any layer.
        source_config, source_config_hex = registry.config(pin,manifest['config'],with_raw=True)
        validate_platform(source_config)
        compressed = sum(d['size'] for d in manifest['layers'])
        budget.charge('layer',compressed)  # Logical compressed size, not retry network accounting.
        budget.check_disk(cache)
        write_json(cache/'sources'/f'{instance_id}.json',{'pin':pin, **provenance,
                   'compressed_layer_bytes':compressed,'source_manifest':manifest,
                   'source_config_hex':source_config_hex})
        env = {k:v for k,v in os.environ.items() if k.lower() in ('http_proxy','https_proxy','no_proxy')}
        env.update({'PATH':'/usr/bin:/bin','HOME':str(cache/'empty-home'),'XDG_CONFIG_HOME':str(cache/'empty-home'),
                    'TMPDIR':str(cache/'copy-tmp')})
        for name in ('empty-home','copy-tmp'): (cache/name).mkdir(exist_ok=True)
        run_checked([tools/'usr/bin/skopeo','--policy',tools/'policy.json',
                     '--registries-conf',tools/'registries.conf','--override-os','linux',
                     '--override-arch','amd64','copy','--src-no-creds','--retry-times','1',
                     'docker://'+pin['source_reference'],f'oci:{layout}:{tag}'],budget,cache=cache,env=env)
        verified = verify_layout(layout,tag)
        verify_same_content(manifest,verified['manifest'],
                            source_config_hex=source_config_hex,local_config=verified['config'])
        run_checked(unpack_command(tools/'usr/bin/umoci',layout,tag,bundle),budget,cache=cache,env=env)
        rootfs = validate_rootfs(bundle)
        record = {**pin,'status':'unpacked_identity_pending','rootfs':str(rootfs),
                  'bundle':str(bundle),'oci_layout':str(layout),'oci_tag':tag,
                  'oci_manifest_digest':verified['manifest_digest'],
                  'selected_manifest_digest':provenance['selected_manifest_digest'],
                  'compressed_layer_bytes':compressed,'cache_bytes':budget.check_disk(cache),
                  'prepared_at':now(),'identity_required':{'repo':task['repo'],'base_commit':task['base_commit'],
                    'cwd':'/testbed','bash_env':'/root/.bashrc'},
                  'source_record':str(cache/'sources'/f'{instance_id}.json'),
                  'retry_transfer_bytes':'not_measured_by_skopeo; compressed_size_budget_only',
                  'internal_copy_concurrency':'skopeo 1.4.1 default; one external copy process'}
        write_json(receipt,record)
        return record
