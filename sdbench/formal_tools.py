"""Official-rootfs SWE and shared-index InterLV resources for the formal runner.

No task questions or scoring fields are read. Construction is CPU/lightweight;
resource preparation is outside Agent timing, at the first relevant attempt.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

from .gemma_agent import tool_schemas
from .interlv_agent import StatefulInterLVTools, initial_instructions
from .swe_oci import (Budget, Registry, install_tools, now, poll_uninterrupted,
                      prepare_environment, sha256, tree_size, validate_task, write_json, lock)

DEFAULT_SWE={'pins':'outputs/data/swe-oci/environments-v1/pins.json',
             'tools':'outputs/cache/swe-oci-tools'}
DEFAULT_INTERLV={
    'index_dir':'outputs/data/interlv-search/mkgw-qwen3-index-v2',
    'kb_file':'outputs/data/interlv-search/mkgw-reconstructed-v6/kgdb.jsonl',
    'image_root':'outputs/data/interlv-search/mkgw-reconstructed-v6/images',
    'asset_manifest':'outputs/data/interlv-search/mkgw-exclusion-v7/manifest.json',
    'model_path':'models/Qwen3-VL-Embedding-2B','device':'cuda:0','attention':'sdpa',
    'offload_between_calls':False}
REPO_IMPORTS={'astropy/astropy':'astropy','django/django':'django','matplotlib/matplotlib':'matplotlib',
    'mwaskom/seaborn':'seaborn','pallets/flask':'flask','psf/requests':'requests','pydata/xarray':'xarray',
    'pylint-dev/pylint':'pylint','pytest-dev/pytest':'pytest','scikit-learn/scikit-learn':'sklearn',
    'sphinx-doc/sphinx':'sphinx','sympy/sympy':'sympy','marshmallow-code/marshmallow':'marshmallow'}
_SIGNALS={signal.SIGINT,signal.SIGTERM,signal.SIGHUP,signal.SIGALRM}


def native_tool_instructions(benchmark):
    if benchmark=='interlv-level2':
        return initial_instructions().replace(
            'Return exactly one JSON action object per turn, with no surrounding prose.',
            'Use the native thinking channel to reason about the next step, then emit exactly one '
            'native function call using the available tool declarations.').replace(
            'Use at most seven interactions.',
            'There is no task time limit or fixed limit on model turns or tool calls.')
    if benchmark!='swe-bench-verified':raise ValueError('unsupported benchmark')
    return ('Work on the user\'s issue in /testbed using the official testbed Python environment. '
            'Inspect and edit the repository, then run relevant tests. Use the native thinking channel, '
            'then emit exactly one native function call: bash for a shell command or finish for a concise '
            'account of changes and checks. There is no task time limit or fixed limit on '
            'model turns. Commands run in /testbed '
            'with a 30 second limit and 8192 byte output preview. The repository is writable; network '
            'and host files are unavailable. Finish when ready.')


def _inside(root,path,*,exists=False):
    path=Path(os.path.abspath(Path(root)/path))
    if not path.is_relative_to(root) or path.resolve()!=path:
        raise ValueError('path must be a real project-local path')
    if exists and not path.exists():raise ValueError('required resource is absent: '+str(path))
    return path


def _workspace(root,run_type,path):
    path=_inside(root,path)
    prefix=root/'outputs/tmp'/run_type
    relative=path.relative_to(prefix) if path.is_relative_to(prefix) else Path('.')
    if len(relative.parts)!=2 or relative.parts[-1]!='repo':
        raise ValueError('workspace must be outputs/tmp/<run_type>/<attempt>/repo')
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    return path


@contextmanager
def _preparation_deadline(seconds=1800):
    """Bound preparation without resetting the runner's cumulative alarm."""
    started=time.monotonic();old_timer=signal.getitimer(signal.ITIMER_REAL)
    old_handler=signal.getsignal(signal.SIGALRM)
    use_local=old_timer[0]<=0 or seconds<old_timer[0]
    def expired(signum,frame):raise TimeoutError('tool preparation exceeded 1800 seconds')
    if use_local:signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,min(seconds,old_timer[0]) if old_timer[0]>0 else seconds)
    try:yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old_handler)
        if old_timer[0]>0:
            signal.setitimer(signal.ITIMER_REAL,max(.001,old_timer[0]-(time.monotonic()-started)),old_timer[1])


def _terminate(process):
    previous=signal.pthread_sigmask(signal.SIG_BLOCK,_SIGNALS)
    try:
        for sig in (signal.SIGTERM,signal.SIGKILL):
            try:os.killpg(process.pid,sig)
            except ProcessLookupError:pass
            until=time.monotonic()+3
            while poll_uninterrupted(process) is None and time.monotonic()<until:time.sleep(.03)
            # A reaped leader does not imply its group is empty. Always send
            # the final KILL to descendants still holding a pipe or workspace.
        if poll_uninterrupted(process) is None:raise RuntimeError('sandbox cleanup did not terminate its process')
    finally:signal.pthread_sigmask(signal.SIG_SETMASK,previous)


class OfficialSandbox:
    """Mount the official rootfs; only this attempt's repo and home are writable."""
    def __init__(self,rootfs,workspace,home,log_dir):
        self.rootfs,self.workspace,self.home,self.log_dir=map(Path,(rootfs,workspace,home,log_dir))
        for path in (self.rootfs,self.workspace,self.home):
            if path.resolve()!=path.absolute() or not path.is_dir():raise ValueError('sandbox paths must be real directories')
        self.log_dir.mkdir(parents=True,exist_ok=True)

    def command(self,command):
        if not isinstance(command,str) or not command.strip() or '\0' in command:raise ValueError('invalid shell command')
        return ['/usr/bin/bwrap','--unshare-user','--uid','0','--gid','0','--unshare-pid','--unshare-net',
            '--unshare-ipc','--unshare-uts','--new-session','--die-with-parent','--cap-drop','ALL','--clearenv',
            '--ro-bind',str(self.rootfs),'/', '--bind',str(self.workspace),'/testbed',
            '--bind',str(self.home),'/root','--proc','/proc','--dev','/dev','--tmpfs','/tmp',
            '--setenv','HOME','/root','--setenv','BASH_ENV','/root/.bashrc',
            '--setenv','PATH','/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/bin:/usr/bin:/bin',
            '--setenv','LANG','C.UTF-8','--setenv','PYTHONDONTWRITEBYTECODE','1',
            '--setenv','XDG_CACHE_HOME','/root/.cache','--chdir','/testbed','--','/bin/bash','-c',
            'source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && '+command]

    def run(self,command,*,timeout_seconds=30,max_output_bytes=8192):
        if (type(timeout_seconds) not in (int,float) or not math.isfinite(timeout_seconds)
                or not 0<timeout_seconds<=300):raise ValueError('invalid command time budget')
        if type(max_output_bytes) is not int or not 0<=max_output_bytes<=16*1024**2:raise ValueError('invalid output limit')
        log=self.log_dir/(time.strftime('%Y%m%d-%H%M%S')+'.swe-tool.'+uuid.uuid4().hex+'.log')
        started=time.monotonic();preview=bytearray();total=0;timed_out=False;overflow=False;process=None
        with log.open('xb') as stream,selectors.DefaultSelector() as selector:
            try:
                process=subprocess.Popen(self.command(command),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,start_new_session=True,env={'PATH':'/usr/bin:/bin'})
                selector.register(process.stdout,selectors.EVENT_READ)
                while selector.get_map():
                    remaining=timeout_seconds-(time.monotonic()-started)
                    if remaining<=0:
                        timed_out=True;_terminate(process)
                    for key,_ in selector.select(max(0,min(.05,remaining))):
                        chunk=os.read(key.fileobj.fileno(),65536)
                        if not chunk:selector.unregister(key.fileobj);continue
                        if total+len(chunk)>64*1024**2:
                            overflow=True;_terminate(process);selector.unregister(key.fileobj);break
                        stream.write(chunk);total+=len(chunk)
                        preview.extend(chunk[:max(0,max_output_bytes-len(preview))])
                while poll_uninterrupted(process) is None:
                    if time.monotonic()-started>=timeout_seconds:
                        timed_out=True;_terminate(process);break
                    time.sleep(.01)
            finally:
                if process is not None:
                    _terminate(process)
                    process.stdout.close()
        return {'exit_code':process.returncode,'timed_out':timed_out,'output_limit_exceeded':overflow,
            'output':preview.decode('utf-8',errors='replace'),'output_bytes':total,'truncated':total>len(preview),
            'elapsed_seconds':time.monotonic()-started,'log_path':str(log)}

    def verify_identity(self,task):
        module=REPO_IMPORTS.get(task['repo'])
        if module is None:raise ValueError('unsupported SWE repository import')
        code=("import importlib,json,subprocess,sys\n"
              "def git(*args): return subprocess.check_output(['git']+list(args)).decode().strip()\n"
              "base="+repr(task['base_commit'])+"\n"
              "image_head=git('rev-parse','HEAD'); before=git('status','--porcelain','--untracked-files=all')\n"
              "image_tree=git('rev-parse',image_head+'^{tree}'); base_tree=git('rev-parse',base+'^{tree}')\n"
              "checkout_to_base=False; checkout_basis=None\n"
              "if image_head!=base:\n"
              " if before: raise ValueError('cannot normalize a dirty official checkout')\n"
              " subprocess.run(['git','merge-base','--is-ancestor',base,image_head],check=True)\n"
              " git('checkout','--detach',base)\n"
              " checkout_to_base=True; checkout_basis={'clean_workspace':True,'same_tree':image_tree==base_tree,'base_is_ancestor':True}\n"
              "head=git('rev-parse','HEAD')\n"
              "remote_result=subprocess.run(['git','config','--get','remote.origin.url'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)\n"
              "if remote_result.returncode not in (0,1): remote_result.check_returncode()\n"
              "remote=None if remote_result.returncode==1 else remote_result.stdout.decode().strip()\n"
              "module=importlib.import_module("+repr(module)+")\n"
              "print('SDBENCH_IDENTITY='+json.dumps({'head':head,'image_head':image_head,"
              "'image_tree':image_tree,'base_tree':base_tree,"
              "'checkout_to_base':checkout_to_base,'checkout_basis':checkout_basis,'git_status_before':before,"
              "'git_status_after':git('status','--porcelain','--untracked-files=all'),"
              "'prefix':sys.prefix,'module':module.__name__,'module_file':getattr(module,'__file__',None),'remote':remote}))")
        result=self.run('python -c '+shlex.quote(code),timeout_seconds=120,max_output_bytes=65536)
        if result['exit_code']!=0 or result['timed_out']:raise ValueError('official environment identity/import command failed')
        records=[line.partition('=')[2] for line in result['output'].splitlines() if line.startswith('SDBENCH_IDENTITY=')]
        if len(records)!=1:raise ValueError('missing or ambiguous rootfs identity result')
        identity=json.loads(records[0]);remote=identity.get('remote','')
        if remote is not None:
            if not isinstance(remote,str):raise ValueError('invalid repository remote')
            remote=remote.removesuffix('.git').removesuffix('/')
        if (identity.get('head')!=task['base_commit'] or identity.get('git_status_before')!=''
                or identity.get('git_status_after')!='' or identity.get('prefix')!='/opt/miniconda3/envs/testbed'
                or identity.get('module')!=module or (remote is not None and remote not in (
                    'https://github.com/'+task['repo'],'http://github.com/'+task['repo'],'git@github.com:'+task['repo']))):
            raise ValueError('rootfs repository, commit, clean tree, Python prefix or import differs')
        identity['repository_identity_basis']=['pinned_official_rootfs','base_commit','repo_module']
        identity['remote_configured']=remote is not None
        return identity


class SWEHandle:
    instructions=native_tool_instructions('swe-bench-verified')
    def __init__(self,owner,task,sandbox,preparation):
        self.owner,self.task,self.sandbox=owner,dict(task),sandbox
        self.preparation=preparation;self.closed=False;self.calls=0;self._final=None;self._archived=False

    def schema_provider(self):return tool_schemas(('bash','finish'))

    def executor(self,action,remaining_seconds):
        if self.closed:raise RuntimeError('attempt handle is closed')
        if (not isinstance(action,dict) or set(action)!={'action','command'} or action['action']!='bash'
                or not isinstance(action['command'],str) or not action['command'].strip() or '\0' in action['command']):
            raise ValueError('bash requires exactly one nonempty command string')
        if remaining_seconds is not None and (type(remaining_seconds) not in (float,int)
                or not math.isfinite(remaining_seconds) or remaining_seconds<=0):
            raise TimeoutError('task deadline reached')
        self.calls+=1
        try:
            self.owner._check_disk()
            result=self.sandbox.run(action['command'],timeout_seconds=(30 if remaining_seconds is None
                                                                     else min(30,remaining_seconds)))
            self.owner._check_disk()
        except Exception as error:
            return {'content':'Sandbox execution failed: '+str(error),'exit_code':1,
                    'error_type':type(error).__name__,'terminal_reason':'tool_execution_failed'}
        if result['output_limit_exceeded']:result['terminal_reason']='tool_execution_failed'
        return {**result,'content':json.dumps(result,ensure_ascii=False)}

    def finalize(self):
        if self._final is not None:return deepcopy(self._final)
        if self.closed:raise RuntimeError('cannot finalize a closed handle')
        filename='.sdbench-export-'+uuid.uuid4().hex+'.patch'
        exported=self.sandbox.home/filename
        command=('set -o noclobber; git -c core.hooksPath=/dev/null add -N -- . && '
                 'git -c diff.external= diff --binary --no-ext-diff --no-textconv '+self.task['base_commit']+
                 ' -- > /root/'+filename)
        result=self.sandbox.run(command,timeout_seconds=120,max_output_bytes=8192)
        self.owner._check_disk()
        if result['exit_code']!=0 or result['timed_out'] or result.get('output_limit_exceeded'):
            raise RuntimeError('complete SWE patch export failed')
        if (exported.is_symlink() or not exported.is_file() or exported.resolve()!=exported
                or not stat.S_ISREG(exported.lstat().st_mode) or exported.stat().st_nlink!=1):
            raise ValueError('patch export must be a private regular file')
        if exported.stat().st_size>16*1024**2:raise RuntimeError('patch export exceeds 16 MiB budget')
        artifact=self.sandbox.workspace/filename
        with exported.open('rb') as reader,artifact.open('xb') as stream:shutil.copyfileobj(reader,stream)
        self.owner._check_disk()
        self._final={'artifacts':[{'path':str(artifact),'name':'patch.diff'}],
                     'tool_calls':self.calls,'preparation':self.preparation,'quality_evaluated':False}
        return deepcopy(self._final)

    def mark_archived(self):
        if self.closed or self._final is None:raise RuntimeError('archive acknowledgement requires an open finalized handle')
        self._archived=True

    def close(self):
        if not self.closed:
            self.closed=True;self.owner._leases-=1;self.owner._handles.discard(self)
            if self._archived:self.owner._cleanup_attempt(self.sandbox.workspace)
            else:self.owner._record({'kind':'swe_workspace_retained','workspace':str(self.sandbox.workspace),
                                     'reason':'finalization or durable archival not acknowledged'})


class OffloadedEmbedder:
    """Keep original embedding semantics; migrate weights within tool timing."""
    def __init__(self,embedder):
        self.embedder=embedder
        self.metadata=embedder.metadata

    def encode(self,items):
        import torch
        try:
            self.embedder.inner.model.to('cuda:0')
            return self.embedder.encode(items)
        finally:
            try:self.embedder.inner.model.to('cpu')
            finally:
                gc.collect()
                torch.cuda.empty_cache()


class InterLVHandle:
    instructions=native_tool_instructions('interlv-level2')
    def __init__(self,owner,index,preparation,workspace):
        from .interlv_retrieval import ToolExecutor
        # The index fingerprints the retrieval adapter's entire source file.
        # Keep those original bytes and apply the formal call budget here only.
        executor=ToolExecutor(index);executor.max_calls=math.inf
        self.owner=owner;self.stateful=StatefulInterLVTools(executor)
        self.preparation=preparation;self.closed=False;self._final=None;self._archived=False;self.workspace=workspace

    def schema_provider(self):return tool_schemas(self.stateful.tool_state()['allowed_actions'])

    def executor(self,action,remaining_seconds):
        if self.closed:raise RuntimeError('attempt handle is closed')
        # The immutable index adapter accepts a finite upper bound. With no
        # trajectory deadline, the total run allocation is an upper bound only;
        # the controller's cumulative alarm always fires before this can expire.
        if remaining_seconds is None:
            remaining_seconds=self.owner.run['budget']['total_seconds']
        return self.stateful(action,remaining_seconds)

    def finalize(self):
        if self._final is None:
            self._final={'artifacts':[],'tool_stats':self.stateful.stats,'preparation':self.preparation,'quality_evaluated':False}
        return deepcopy(self._final)

    def mark_archived(self):
        if self.closed or self._final is None:raise RuntimeError('archive acknowledgement requires an open finalized handle')
        self._archived=True

    def close(self):
        if not self.closed:
            self.closed=True;self.owner._handles.discard(self);self.stateful=None
            if self._archived:self.owner._cleanup_attempt(self.workspace)


class ToolResources:
    def __init__(self,root,run):
        self.root=Path(root).absolute()
        if self.root.resolve()!=self.root:raise ValueError('project root must be real')
        self.run=deepcopy(run)
        if run.get('run_type') not in ('smoke','formal'):raise ValueError('unsupported run type')
        if not re.fullmatch(r'\d{8}-\d{6}-[a-z0-9][a-z0-9-]*',run.get('run_tag','')):raise ValueError('unsafe run tag')
        self.directory=_inside(self.root,run['run_directory'],exists=True)
        self.settings=run.get('tool_resources',{})
        self.swe={**DEFAULT_SWE,**self.settings.get('swe',{})}
        self.interlv={**DEFAULT_INTERLV,**self.settings.get('interlv',{})}
        if set(self.interlv)&{'embedding_model','model_dir'}:raise ValueError('retriever model configuration must use model_path')
        offload=self.interlv['offload_between_calls']
        if type(offload) is not bool:raise ValueError('offload_between_calls must be a boolean')
        if offload and self.interlv['device']!='cuda:0':
            raise ValueError('offload_between_calls requires device=cuda:0')
        if run['run_type']=='formal':
            for benchmark in (run.get('sources') or ('swe-bench-verified','interlv-level2')):
                self._validate_hash_config(benchmark)
        self.cache=self.root/'outputs/cache'/('swe-formal-'+run['run_tag'])
        self.events=[];self._cache_lock=None;self._leases=0;self._handles=set()
        previous=_inside(self.root,self.directory/'tool-resources.json')
        if previous.exists():
            document=json.loads(previous.read_text())
            if (document.get('run_tag')!=run['run_tag'] or document.get('run_type')!=run['run_type']
                    or document.get('settings')!={'swe':self.swe,'interlv':self.interlv}
                    or not isinstance(document.get('events'),list)
                    or any(not isinstance(event,dict) for event in document['events'])):
                raise ValueError('existing tool resource record identity, settings or events differ')
            self.events=deepcopy(document['events'])
        self._current_id=None;self._pins=None;self._pins_hash=None
        self._index=None;self._interlv_record=None;self.closed=False
        self._attempt_ledger=_inside(self.root,self.directory/'tool-workspaces.json')
        self._attempts=[]
        if self._attempt_ledger.exists():
            ledger=json.loads(self._attempt_ledger.read_text())
            if ledger.get('run_tag')!=run['run_tag']:raise ValueError('workspace ledger owner differs')
            self._attempts=ledger['workspaces']
            if not isinstance(self._attempts,list) or len(set(self._attempts))!=len(self._attempts):
                raise ValueError('invalid workspace ledger')
            for workspace in self._attempts:self._attempt_paths(workspace)

    def _validate_hash_config(self,benchmark):
        if benchmark=='swe-bench-verified':
            value=self.swe.get('pins_sha256')
            if not isinstance(value,str) or not re.fullmatch('[0-9a-f]{64}',value):
                raise ValueError('formal SWE requires a nonempty pins_sha256')
        elif benchmark=='interlv-level2':
            value=self.interlv.get('input_sha256')
            if (not isinstance(value,dict) or not value or any(
                    not isinstance(key,str) or not key or Path(key).is_absolute() or '..' in Path(key).parts
                    or not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest)
                    for key,digest in value.items())):
                raise ValueError('formal InterLV requires nonempty valid input_sha256')

    def _attempt_paths(self,workspace):
        workspace=_inside(self.root,workspace)
        prefix=self.root/'outputs/tmp'/self.run['run_type']
        relative=workspace.relative_to(prefix) if workspace.is_relative_to(prefix) else Path('.')
        if len(relative.parts)!=2 or relative.parts[-1]!='repo':raise ValueError('unsafe registered workspace')
        return workspace,_inside(self.root,workspace.parent/'home')

    def _register_attempt(self,workspace):
        self._attempt_paths(workspace)
        if str(workspace) not in self._attempts:
            self._attempts.append(str(workspace))
            write_json(self._attempt_ledger,{'run_tag':self.run['run_tag'],'workspaces':self._attempts})

    def _attempt_bytes(self):
        return sum(tree_size(path) for workspace in self._attempts for path in self._attempt_paths(workspace))

    def _check_disk(self,*,additional_bytes=0,cache=None):
        budget=Budget();cache=cache or self.cache
        if shutil.disk_usage(cache if cache.exists() else self.root).free<budget.min_free_bytes:
            raise RuntimeError('minimum free disk reserve reached')
        total=tree_size(cache)+self._attempt_bytes()+additional_bytes
        if total>budget.cache_bytes:raise RuntimeError('OCI cache and retained workspaces exceed disk budget')
        return total

    def _cleanup_attempt(self,workspace):
        if str(workspace) not in self._attempts:raise ValueError('cannot clean an unregistered workspace')
        paths=self._attempt_paths(workspace)
        for path in paths:
            if path.exists() and not path.is_dir():raise ValueError('registered workspace is not a directory')
        for path in paths:
            if path.exists():shutil.rmtree(path)
        self._record({'kind':'workspace_cleanup','workspace':str(workspace),'durable_archival_acknowledged':True})

    def _record(self,event):
        self.events.append({'at':now(),**event})
        write_json(self.directory/'tool-resources.json',{'run_tag':self.run['run_tag'],'run_type':self.run['run_type'],
                   'settings':{'swe':self.swe,'interlv':self.interlv},'events':self.events})

    def _open_cache(self):
        if self._cache_lock is not None:return
        _inside(self.root,self.cache)
        self.cache.mkdir(parents=True,exist_ok=True)
        stream=(self.cache/'controller.lock').open('a')
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close();raise RuntimeError('formal OCI cache is already leased') from None
        self._cache_lock=stream
        marker=self.cache/'owner.json';expected={'root':str(self.root),'run_tag':self.run['run_tag']}
        if marker.exists() and json.loads(marker.read_text())!=expected:raise ValueError('cache owner differs')
        write_json(marker,expected)
        (self.cache/'README.md').write_text('# Dedicated formal OCI cache\n\nOne task bundle shared across methods. '
            'owner.json and controller.lock bind this cache to one run. sources/receipts are retained; '
            'unleased bundles, OCI blobs and copy-tmp may be evicted after provenance archival.\n')

    def _evict_swe(self,next_id):
        self._open_cache()
        if self._leases:raise RuntimeError('cannot evict an environment with active leases')
        with lock(self.cache/'prepare.lock'):
            return self._evict_swe_unlocked(next_id)

    def _evict_swe_unlocked(self,next_id):
        for name in ('oci','bundles','copy-tmp'):
            path=self.cache/name
            if path.is_symlink() or path.resolve()!=path:raise ValueError('unsafe cache child for eviction')
        history=self.directory/'tool-resource-history';history.mkdir(exist_ok=True)
        (history/'README.md').write_text('# Tool resource history\n\nEviction JSON preserves original immutable source and receipt metadata before disposable OCI data is removed.\n')
        archive=history/(time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex+'.json')
        metadata={}
        for name in ('sources','receipts'):
            directory=self.cache/name
            if directory.is_symlink():raise ValueError('unsafe metadata cache directory')
            for path in directory.glob('*.json') if directory.exists() else ():
                if path.is_symlink() or not path.is_file():raise ValueError('unsafe cache metadata')
                metadata[str(path.relative_to(self.cache))]={'sha256':sha256(path),'value':json.loads(path.read_text())}
        write_json(archive,{'run_tag':self.run['run_tag'],'old_task':self._current_id,'next_task':next_id,'metadata':metadata})
        # The cache is unique to this run and protected by a lifetime flock. Do
        # not follow image symlinks and never delete source/receipt provenance.
        for name in ('bundles','oci','copy-tmp'):
            path=self.cache/name
            if path.exists():shutil.rmtree(path)
        self._record({'kind':'swe_cache_eviction','next_task':next_id,'archived_metadata':str(archive)})
        self._current_id=None

    def _prepare_swe(self,task):
        if self.run['run_type']=='formal':self._validate_hash_config('swe-bench-verified')
        self._open_cache()
        pins_path=_inside(self.root,self.swe['pins'],exists=True)
        pins_hash=sha256(pins_path)
        if self.swe.get('pins_sha256') not in (None,pins_hash):raise ValueError('official image pin snapshot changed')
        if self._pins_hash not in (None,pins_hash):raise ValueError('official pin file changed after initial resource load')
        if self._pins is None:
            document=json.loads(pins_path.read_text())
            if document.get('status')!='complete':raise ValueError('official image pin set is incomplete')
            self._pins={pin['instance_id']:pin for pin in document['pins']}
            if len(self._pins)!=len(document['pins']):raise ValueError('duplicate official image pin')
            self._pins_hash=pins_hash
        pin=self._pins.get(task['instance_id'])
        if pin is None or any(pin.get(key)!=value for key,value in task.items()):raise ValueError('task metadata differs from pinned environment')
        if self._leases and self._current_id!=task['instance_id']:raise RuntimeError('cannot change task while environment is leased')
        bundles=self.cache/'bundles'
        existing=[p.name for p in bundles.iterdir()] if bundles.exists() else []
        if existing and existing!=[task['instance_id']]:self._evict_swe(task['instance_id'])
        self._check_disk()
        budget=Budget();budget.cache_bytes-=self._attempt_bytes()
        tools=_inside(self.root,self.swe['tools'],exists=True)
        started=time.monotonic()
        with _preparation_deadline():
            install_tools(tools,budget)
            receipt=prepare_environment(pin,self.cache,tools,Registry(budget),budget,max_bundles=1)
        self._current_id=task['instance_id']
        self._record({'kind':'swe_environment','instance_id':task['instance_id'],'pins_sha256':pins_hash,
                      'preparation_seconds':time.monotonic()-started,'receipt':receipt,'budget_used':budget.used})
        return receipt

    def _load_interlv(self):
        if self.run['run_type']=='formal':self._validate_hash_config('interlv-level2')
        from scripts.stage1.run_interlv_agent_smoke import index_snapshot
        from .interlv_retrieval import LocalIndex,QwenEmbedder
        started=time.monotonic();paths={key:_inside(self.root,self.interlv[key],exists=True)
            for key in ('index_dir','kb_file','image_root','asset_manifest')}
        snapshot=index_snapshot(self.root,**paths)
        expected=self.interlv.get('input_sha256')
        if expected is not None and expected!=snapshot:raise ValueError('InterLV resource snapshot changed')
        embedding=json.loads((paths['index_dir']/'manifest.json').read_text())['embedding']
        index=LocalIndex(paths['index_dir'],kb_file=paths['kb_file'],image_root=paths['image_root'],
                         embedder=SimpleNamespace(metadata=deepcopy(embedding)))
        device=self.interlv['device']
        if device=='cuda:0':
            configured=os.environ.get('CUDA_VISIBLE_DEVICES')
            if configured not in (None,self.run['gpu_uuid']):raise ValueError('retrieval CUDA visibility differs from assigned GPU')
            os.environ['CUDA_VISIBLE_DEVICES']=self.run['gpu_uuid']
        model=self.root/self.interlv['model_path']
        if model.absolute()!=self.root/'models/Qwen3-VL-Embedding-2B':raise ValueError('unsupported embedding model resource')
        offload=self.interlv['offload_between_calls']
        embedder=QwenEmbedder(model,device='cpu' if offload else device,attention=self.interlv['attention'])
        if embedder.metadata!=embedding:raise ValueError('query embedder metadata differs from fixed index')
        index.embedder=OffloadedEmbedder(embedder) if offload else embedder
        record={'kind':'interlv_initialization','input_sha256':snapshot,'embedding':embedder.metadata,
                'device':device,'offload_between_calls':offload,'idle_device':'cpu' if offload else device,
                'migration_timing':'inside_tool_call' if offload else None,
                'preparation_seconds':time.monotonic()-started}
        self._record(record)
        return index,record

    def start_attempt(self,benchmark,task_metadata,workspace,log_dir):
        if self.closed:raise RuntimeError('tool resources are closed')
        if benchmark not in ('swe-bench-verified','interlv-level2'):raise ValueError('unsupported benchmark')
        workspace=_workspace(self.root,self.run['run_type'],workspace)
        logs=_inside(self.root,log_dir)
        if not logs.is_relative_to(self.root/'outputs/logs'):raise ValueError('logs must stay under outputs/logs')
        logs.mkdir(parents=True,exist_ok=True)
        started=time.monotonic()
        if benchmark=='swe-bench-verified':
            task=validate_task(task_metadata)
            with _preparation_deadline():handle=self._start_swe(task,workspace,logs,started)
        else:
            if (not isinstance(task_metadata,dict) or set(task_metadata)!={'id'}
                    or type(task_metadata.get('id')) is not int):
                raise ValueError('InterLV metadata requires an integer id')
            if self._index is None:self._index,self._interlv_record=self._load_interlv()
            self._register_attempt(workspace)
            workspace.mkdir()
            handle=InterLVHandle(self,self._index,{'seconds':time.monotonic()-started,
                'shared_initialization':self._interlv_record,'outside_agent_timing':True},workspace)
        self._handles.add(handle)
        return handle

    def _start_swe(self,task,workspace,logs,started):
        receipt=self._prepare_swe(task)
        rootfs=Path(receipt['rootfs']).absolute();source=rootfs/'testbed'
        if source.resolve()!=source or not source.is_dir():raise ValueError('official source must be a real directory')
        cache=self.cache if self.cache.exists() else rootfs
        self._check_disk(additional_bytes=tree_size(source),cache=cache)
        self._register_attempt(workspace)
        shutil.copytree(source,workspace,copy_function=shutil.copy2,symlinks=True)
        for directory,dirs,files in os.walk(workspace,followlinks=False):
            Path(directory).chmod(Path(directory).stat().st_mode|0o700)
            for name in files:
                path=Path(directory)/name
                if not path.is_symlink():path.chmod(path.stat().st_mode|0o600)
        home=workspace.parent/'home';home.mkdir()
        rc=rootfs/'root/.bashrc'
        if rc.is_symlink() or not rc.is_file():raise ValueError('official root .bashrc absent or linked')
        shutil.copy2(rc,home/'.bashrc');(home/'.cache').mkdir()
        sandbox=OfficialSandbox(rootfs,workspace,home,logs)
        identity=sandbox.verify_identity(task)
        self._check_disk(cache=cache)
        preparation={'seconds':time.monotonic()-started,'receipt':receipt,'identity':identity,'outside_agent_timing':True}
        self._leases+=1
        return SWEHandle(self,task,sandbox,preparation)

    def close(self):
        if self.closed:return
        errors=[]
        for handle in list(self._handles):
            try:handle.close()
            except BaseException as error:errors.append(error)
        self._index=None;self._interlv_record=None;gc.collect()
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():torch.cuda.empty_cache()
        if self._cache_lock is not None:self._cache_lock.close();self._cache_lock=None
        self.closed=True
        if errors:raise errors[0]
