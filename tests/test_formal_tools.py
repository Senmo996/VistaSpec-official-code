"""Synthetic formal tool integration tests; no models or benchmark questions."""
import importlib
import hashlib
import io
import json
import math
import os
import re
import signal
import shlex
import subprocess
import sys
import time
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
TASK={'instance_id':'pytest-dev__pytest-1','repo':'pytest-dev/pytest','base_commit':'a'*40,
      'version':'1','image':'swebench/sweb.eval.x86_64.pytest-dev_1776_pytest-1:latest'}


class InterLVCallBudgetTest(unittest.TestCase):
    def test_index_adapter_default_and_original_budget_validation_preserved(self):
        from sdbench.interlv_retrieval import ToolExecutor
        self.assertEqual(ToolExecutor(object()).max_calls,7)
        with self.assertRaises(ValueError):ToolExecutor(object(),max_calls=30)

    def test_existing_index_adapter_sha256_matches_actual_source(self):
        manifest=json.loads((ROOT/'outputs/data/interlv-search/mkgw-qwen3-index-v2/manifest.json').read_text())
        expected=manifest['embedding']['adapter_sha256']
        actual=hashlib.sha256((ROOT/'sdbench/interlv_retrieval.py').read_bytes()).hexdigest()
        self.assertEqual(expected,'37aec1c2be870abce6c5cb00ad4edc54a372713dc72ec43ffda7bfd871a3fce1')
        self.assertEqual(actual,expected)


class FormalToolsTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('sdbench.formal_tools'),'formal tool resource layer missing')
        self.m=importlib.import_module('sdbench.formal_tools')
        self.original_budget=self.m.Budget
        for target in ('sdbench.formal_tools.install_tools','sdbench.formal_tools.prepare_environment',
                       'sdbench.swe_oci.Registry._request','sdbench.interlv_retrieval.QwenEmbedder'):
            guard=patch(target,side_effect=AssertionError('real network/model preparation is forbidden in CPU tests'))
            guard.start();self.addCleanup(guard.stop)
        parent=ROOT/'outputs/tmp/smoke';parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=parent,prefix='formal-tools-unit-')
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.run={'run_tag':'20261022-120000-synthetic','run_type':'smoke','gpu_uuid':'synthetic',
                  'run_directory':'outputs/experiments/smoke/formal-tools/synthetic',
                  'tool_resources':{'interlv':{'device':'cpu'}}}
        (self.root/self.run['run_directory']).mkdir(parents=True)
        self.workspace=self.root/'outputs/tmp/smoke/attempt1/repo'
        self.logs=self.root/'outputs/logs/eval/smoke/attempt1'
        self.resources=self.m.ToolResources(self.root,self.run)
        self.addCleanup(self.resources.close)

    def fake_rootfs(self):
        rootfs=self.root/'fixture-rootfs'
        (rootfs/'testbed/.git').mkdir(parents=True)
        (rootfs/'testbed/a.py').write_text('original\n')
        (rootfs/'testbed/hard.py').hardlink_to(rootfs/'testbed/a.py')
        (rootfs/'root').mkdir();(rootfs/'root/.bashrc').write_text('# official rc\n')
        (rootfs/'opt/miniconda3').mkdir(parents=True)
        return rootfs

    def fake_identity(self):
        return {'head':TASK['base_commit'],'git_status_before':'','git_status_after':'',
                'prefix':'/opt/miniconda3/envs/testbed','module':'pytest','module_file':'/testbed/pytest.py',
                'remote':'https://github.com/pytest-dev/pytest.git'}

    def start_fake_swe(self,workspace=None):
        rootfs=self.fake_rootfs() if not (self.root/'fixture-rootfs').exists() else self.root/'fixture-rootfs'
        self.receipt={**TASK,'rootfs':str(rootfs),'source_digest':'sha256:'+'b'*64,
                      'oci_manifest_digest':'sha256:'+'c'*64,'status':'unpacked_identity_pending'}
        with patch.object(self.resources,'_prepare_swe',return_value=self.receipt), \
             patch.object(self.m.OfficialSandbox,'verify_identity',return_value=self.fake_identity()):
            return self.resources.start_attempt('swe-bench-verified',TASK,workspace or self.workspace,self.logs)

    def test_native_instructions_have_no_task_deadline_or_fixed_turn_limit(self):
        for benchmark in ('swe-bench-verified','interlv-level2'):
            text=self.m.native_tool_instructions(benchmark)
            self.assertIn('no task time limit or fixed limit',text)
            self.assertNotIn('30 model turns',text)
            self.assertNotIn('30 interactions',text)
            self.assertNotIn('seven',text)
            self.assertNotIn('JSON action object',text)
            self.assertIn('native',text)
        self.assertIn('30 second limit',self.m.native_tool_instructions('swe-bench-verified'))

    def test_interlv_more_than_thirty_calls_succeed_with_real_executor_and_keep_time_budget(self):
        deadlines=[]
        class Index:
            manifest={'assets':{}}
            image_hashes={}
            def text_search(self,query,deadline=None):
                deadlines.append(deadline)
                return [{'row_index':0,'score':1.,'text':'synthetic evidence'}]
            def image_path(self,row):return None
        with patch.object(self.resources,'_load_interlv',return_value=(Index(),{})), \
                patch('sdbench.interlv_retrieval.time.monotonic',return_value=100):
            handle=self.resources.start_attempt('interlv-level2',{'id':1},self.workspace,self.logs)
            for index in range(32):
                observation=handle.executor({'action':'local_text_search','query':f'synthetic {index}'},7)
                self.assertNotIn('error_type',observation)
                self.assertNotIn('terminal_reason',observation)
            summary=handle.finalize()
            self.assertEqual(summary['tool_stats']['calls'],32)
            self.assertEqual(summary['tool_stats']['successful_calls'],32)
            self.assertEqual(deadlines,[107]*32)
            json.dumps(summary,allow_nan=False)  # Internal infinity must never enter artifacts.
            invalid=handle.executor({'action':'local_text_search','query':'synthetic'},0)
            self.assertEqual(invalid['terminal_reason'],'tool_execution_failed')
            self.assertEqual(handle.stateful.stats['calls'],32)

    def test_swe_copy_is_independent_and_uses_official_rc(self):
        handle=self.start_fake_swe()
        self.assertNotEqual((self.workspace/'a.py').stat().st_ino,(self.root/'fixture-rootfs/testbed/a.py').stat().st_ino)
        self.assertNotEqual((self.workspace/'a.py').stat().st_ino,(self.workspace/'hard.py').stat().st_ino)
        self.assertEqual((handle.sandbox.home/'.bashrc').read_text(),'# official rc\n')
        (self.workspace/'a.py').write_text('changed\n')
        self.assertEqual((self.root/'fixture-rootfs/testbed/a.py').read_text(),'original\n')

    def test_bwrap_mounts_only_rootfs_workspace_and_attempt_home(self):
        handle=self.start_fake_swe();argv=handle.sandbox.command('echo hello')
        self.assertIn('--unshare-net',argv);self.assertIn('--unshare-pid',argv)
        self.assertIn('--clearenv',argv);self.assertIn('--uid',argv)
        self.assertNotIn('PYTHONPATH',argv);self.assertNotIn('PYTEST_DISABLE_PLUGIN_AUTOLOAD',argv)
        mounts=[argv[i+1:i+3] for i,x in enumerate(argv) if x in ('--bind','--ro-bind')]
        self.assertEqual(mounts,[[str(self.root/'fixture-rootfs'),'/'],[str(self.workspace),'/testbed'],
                                [str(handle.sandbox.home),'/root']])
        self.assertIn('/root/.bashrc',argv)
        self.assertIn('conda activate testbed',argv[-1])

    def test_swe_identity_rejects_wrong_commit_dirty_tree_wrong_prefix_or_module(self):
        handle=self.start_fake_swe();good=self.fake_identity()
        for update in ({'head':'0'*40},{'git_status_before':'?? rogue'},
                       {'git_status_after':' M a.py'},{'prefix':'/usr'},
                       {'module':'unrelated'},{'remote':'https://github.com/evil/project.git'}):
            result={'exit_code':0,'timed_out':False,'output':'SDBENCH_IDENTITY='+json.dumps({**good,**update})+'\n'}
            with self.subTest(update=update),patch.object(handle.sandbox,'run',return_value=result):
                with self.assertRaises(ValueError):handle.sandbox.verify_identity(TASK)

    def test_swe_identity_accepts_missing_remote_but_rejects_other_git_errors(self):
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        handle=self.start_fake_swe()
        def identity_result(remote_code,remote_url=b''):
            def run(command,**kwargs):
                def git_output(argv):
                    if argv[1:]==['rev-parse','HEAD']:return TASK['base_commit'].encode()
                    if argv[1:]==['rev-parse',TASK['base_commit']+'^{tree}']:return b'b'*40
                    if argv[1:]==['status','--porcelain','--untracked-files=all']:return b''
                    if remote_code:raise subprocess.CalledProcessError(remote_code,argv)
                    return remote_url
                output=io.StringIO()
                with patch('subprocess.check_output',side_effect=git_output), \
                     patch('subprocess.run',return_value=subprocess.CompletedProcess(
                         ['git','config','--get','remote.origin.url'],remote_code,remote_url,b'')), \
                     patch('importlib.import_module',return_value=SimpleNamespace(__name__='pytest',__file__='/testbed/pytest.py')), \
                     patch.object(sys,'prefix','/opt/miniconda3/envs/testbed'),redirect_stdout(output):
                    try:exec(shlex.split(command)[2],{})
                    except subprocess.CalledProcessError:return {'exit_code':remote_code,'timed_out':False,'output':output.getvalue()}
                return {'exit_code':0,'timed_out':False,'output':output.getvalue()}
            return run
        with patch.object(handle.sandbox,'run',side_effect=identity_result(1)):
            identity=handle.sandbox.verify_identity(TASK)
        self.assertIsNone(identity['remote'])
        for code,url in ((2,b''),(128,b''),(0,b'https://github.com/evil/project.git'),(0,b'')):
            with self.subTest(code=code,url=url),patch.object(handle.sandbox,'run',side_effect=identity_result(code,url)):
                with self.assertRaises(ValueError):handle.sandbox.verify_identity(TASK)

    def identity_runner_in_repository(self,repository):
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        def run(command,**kwargs):
            output=io.StringIO();old=Path.cwd()
            try:
                os.chdir(repository)
                with patch('importlib.import_module',return_value=SimpleNamespace(__name__='pytest',__file__='/testbed/pytest.py')), \
                     patch.object(sys,'prefix','/opt/miniconda3/envs/testbed'),redirect_stdout(output):
                    try:exec(shlex.split(command)[2],{})
                    except (subprocess.CalledProcessError,ValueError):
                        return {'exit_code':1,'timed_out':False,'output':output.getvalue()}
            finally:os.chdir(old)
            return {'exit_code':0,'timed_out':False,'output':output.getvalue()}
        return run

    def identity_git_fixture(self,case):
        repository=self.root/('identity-git-'+case);repository.mkdir()
        def git(*args):
            return subprocess.check_output(['git','-c','user.name=Synthetic Test',
                '-c','user.email=synthetic@example.invalid',*args],cwd=repository,stderr=subprocess.DEVNULL).decode().strip()
        git('init','-q');git('config','core.filemode','true')
        (repository/'module.py').write_text('original\n');(repository/'module.py').chmod(0o644)
        git('add','module.py');git('commit','-qm','synthetic base')
        return repository,git,git('rev-parse','HEAD')

    def test_official_setup_commit_normalizes_clean_descendant_with_actual_tree_provenance(self):
        handle=self.start_fake_swe()
        for case in ('empty_commit','content_change','mode_change','content_and_mode_change'):
            with self.subTest(case=case):
                repository,git,base=self.identity_git_fixture(case)
                if case in ('content_change','content_and_mode_change'):
                    (repository/'module.py').write_text('official setup\n')
                if case in ('mode_change','content_and_mode_change'):(repository/'module.py').chmod(0o755)
                git('add','module.py');git('commit','--allow-empty','-qm','synthetic setup')
                image_head=git('rev-parse','HEAD');image_tree=git('rev-parse','HEAD^{tree}')
                base_tree=git('rev-parse',base+'^{tree}')
                with patch.object(handle.sandbox,'run',side_effect=self.identity_runner_in_repository(repository)):
                    try:result=handle.sandbox.verify_identity({**TASK,'base_commit':base})
                    except ValueError as exc:self.fail('clean official setup descendant must normalize: '+str(exc))
                self.assertEqual(result['head'],base);self.assertEqual(result['image_head'],image_head)
                self.assertEqual(result.get('image_tree'),image_tree);self.assertEqual(result.get('base_tree'),base_tree)
                self.assertEqual(result['checkout_basis'],{'clean_workspace':True,'base_is_ancestor':True,
                    'same_tree':case=='empty_commit'})
                self.assertTrue(result['checkout_to_base']);self.assertEqual(git('rev-parse','HEAD'),base)
                self.assertEqual(git('status','--porcelain','--untracked-files=all'),'')
                self.assertEqual(result['git_status_before'],'');self.assertEqual(result['git_status_after'],'')
                self.assertEqual((repository/'module.py').read_text(),'original\n')
                self.assertEqual((repository/'module.py').stat().st_mode&0o111,0)

    def test_official_setup_commit_rejects_dirty_nonancestor_or_missing_base_without_checkout(self):
        handle=self.start_fake_swe()
        for case in ('non_ancestor','dirty_workspace','untracked_workspace','missing_base'):
            with self.subTest(case=case):
                repository,git,base=self.identity_git_fixture(case)
                if case=='non_ancestor':git('checkout','--orphan','unrelated')
                git('commit','--allow-empty','-qm','synthetic setup');image_head=git('rev-parse','HEAD')
                if case=='dirty_workspace':(repository/'module.py').write_text('dirty\n')
                if case=='untracked_workspace':(repository/'untracked.py').write_text('untracked\n')
                if case=='missing_base':base='f'*40
                with patch.object(handle.sandbox,'run',side_effect=self.identity_runner_in_repository(repository)):
                    with self.assertRaises(ValueError):handle.sandbox.verify_identity({**TASK,'base_commit':base})
                self.assertEqual(git('rev-parse','HEAD'),image_head)

    def test_patch_includes_untracked_and_is_regular_workspace_artifact(self):
        handle=self.start_fake_swe();calls=[]
        def run(command,**kwargs):
            calls.append(command)
            match=re.search(r'> (/root/[A-Za-z0-9.-]+)',command)
            if match:(handle.sandbox.home/Path(match[1]).name).write_bytes(b'diff --git a/new.py b/new.py\n')
            return {'exit_code':0,'timed_out':False,'truncated':False,'output':'diff --git a/new.py b/new.py\n',
                    'output_bytes':33,'elapsed_seconds':.01,'log_path':str(self.logs/'diff.log')}
        with patch.object(handle.sandbox,'run',side_effect=run):result=handle.finalize()
        self.assertIn('add -N',calls[0]);self.assertIn('--binary',calls[0]);self.assertIn(TASK['base_commit'],calls[0])
        artifact=result['artifacts'][0];path=Path(artifact['path'])
        self.assertTrue(path.is_file());self.assertFalse(path.is_symlink())
        self.assertTrue(path.is_relative_to(self.workspace));self.assertEqual(artifact['name'],'patch.diff')
        self.assertEqual(handle.finalize(),result)

    def test_patch_exports_original_bytes_separate_from_shell_output(self):
        handle=self.start_fake_swe();payload=b'diff --git a/\xff b/\xff\nGIT binary patch\n'
        def run(command,**kwargs):
            match=re.search(r'> (/root/[A-Za-z0-9.-]+)',command)
            self.assertIsNotNone(match,'patch must use a dedicated binary export file')
            (handle.sandbox.home/Path(match[1]).name).write_bytes(payload)
            return {'exit_code':0,'timed_out':False,'truncated':False,'output':'unrelated shell startup output'}
        with patch.object(handle.sandbox,'run',side_effect=run):result=handle.finalize()
        self.assertEqual(Path(result['artifacts'][0]['path']).read_bytes(),payload)

    def test_swe_rejects_prompt_metadata_before_preparation(self):
        with patch.object(self.resources,'_prepare_swe',side_effect=AssertionError('preparation reached')):
            with self.assertRaises(ValueError):
                self.resources.start_attempt('swe-bench-verified',{**TASK,'patch':'gold'},self.workspace,self.logs)

    def test_workspace_escape_and_existing_directory_rejected(self):
        with self.assertRaises(ValueError):self.start_fake_swe(self.root/'outside')
        self.workspace.mkdir(parents=True)
        with self.assertRaises(FileExistsError):self.start_fake_swe()

    def test_closed_handle_rejects_commands_and_releases_lease(self):
        handle=self.start_fake_swe();self.assertEqual(self.resources._leases,1)
        handle.close();handle.close();self.assertEqual(self.resources._leases,0)
        with self.assertRaises(RuntimeError):handle.executor({'action':'bash','command':'true'},10)

    def test_eviction_refuses_live_lease_and_preserves_sources(self):
        self.resources._open_cache()
        cache=self.resources.cache
        for name in ('oci','bundles','copy-tmp','sources','receipts'):(cache/name).mkdir(exist_ok=True)
        (cache/'sources/one.json').write_text('{}');(cache/'receipts/one.json').write_text('{}')
        self.resources._leases=1
        with self.assertRaises(RuntimeError):self.resources._evict_swe('next-task')
        self.resources._leases=0
        self.resources._evict_swe('next-task')
        self.assertFalse((cache/'oci').exists());self.assertFalse((cache/'bundles').exists())
        self.assertTrue((cache/'sources/one.json').exists());self.assertTrue((cache/'receipts/one.json').exists())
        self.assertTrue(self.resources.events[-1]['archived_metadata'])

    def test_eviction_rejects_symlinked_cache_child(self):
        self.resources._open_cache();outside=self.root/'outside';outside.mkdir()
        (self.resources.cache/'oci').symlink_to(outside,target_is_directory=True)
        with self.assertRaises(ValueError):self.resources._evict_swe('next')
        self.assertTrue(outside.is_dir())

    def test_cache_is_exclusive_between_resource_managers(self):
        self.resources._open_cache();second=self.m.ToolResources(self.root,self.run)
        self.addCleanup(second.close)
        with self.assertRaises(RuntimeError):second._open_cache()

    def test_eviction_respects_active_prepare_lock(self):
        import fcntl
        self.resources._open_cache()
        with (self.resources.cache/'prepare.lock').open('a') as locked:
            fcntl.flock(locked,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(RuntimeError):self.resources._evict_swe('next')

    def test_whole_swe_attempt_preparation_has_deadline_including_identity(self):
        events=[]
        from contextlib import contextmanager
        @contextmanager
        def deadline(*args):
            events.append('entered');yield;events.append('exited')
        rootfs=self.fake_rootfs();receipt={**TASK,'rootfs':str(rootfs)}
        def identity(*args):
            self.assertEqual(events,['entered']);return self.fake_identity()
        with patch.object(self.resources,'_prepare_swe',return_value=receipt), \
             patch.object(self.m,'_preparation_deadline',deadline), \
             patch.object(self.m.OfficialSandbox,'verify_identity',side_effect=identity):
            self.resources.start_attempt('swe-bench-verified',TASK,self.workspace,self.logs)
        self.assertEqual(events,['entered','exited'])

    def test_interlv_rejects_arbitrary_metadata_fields(self):
        with patch.object(self.resources,'_load_interlv',side_effect=AssertionError('resources loaded')):
            with self.assertRaises(ValueError):
                self.resources.start_attempt('interlv-level2',{'id':1,'gold_answer':'private'},self.workspace,self.logs)

    def test_interlv_real_executor_empty_results_do_not_impose_turn_limit(self):
        class Index:
            manifest={'assets':{}}
            def text_search(self,query,deadline=None):return []
        handle=self.m.InterLVHandle(self.resources,Index(),{},self.workspace)
        self.addCleanup(handle.close)
        executor=handle.stateful.executor
        for _ in range(32):executor({'action':'local_text_search','query':'synthetic'},10)
        self.assertEqual(executor.stats['calls'],32)
        self.assertEqual(executor.stats['successful_calls'],32)

    def test_interlv_full_validation_and_embedder_load_happen_once(self):
        from types import SimpleNamespace
        embedding={'model_revision':'synthetic','dimension':2}
        for key in ('index_dir','image_root','model_path'):
            (self.root/self.resources.interlv[key]).mkdir(parents=True)
        for key in ('kb_file','asset_manifest'):
            path=self.root/self.resources.interlv[key];path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{}')
        (self.root/self.resources.interlv['index_dir']/'manifest.json').write_text(json.dumps({'embedding':embedding}))
        index=SimpleNamespace(manifest={'assets':{}},embedder=None)
        with patch('scripts.stage1.run_interlv_agent_smoke.index_snapshot',return_value={'synthetic':'hash'}) as snapshot, \
             patch('sdbench.interlv_retrieval.LocalIndex',return_value=index) as local_index, \
             patch('sdbench.interlv_retrieval.QwenEmbedder',return_value=SimpleNamespace(metadata=embedding)) as encoder:
            self.resources.start_attempt('interlv-level2',{'id':1},self.workspace,self.logs)
            self.resources.start_attempt('interlv-level2',{'id':2},
                self.root/'outputs/tmp/smoke/attempt2/repo',self.logs)
        self.assertEqual(snapshot.call_count,1);self.assertEqual(local_index.call_count,1)
        self.assertEqual(encoder.call_count,1)
        self.assertEqual(encoder.call_args.kwargs['device'],'cpu')

    def test_offload_requires_explicit_boolean_and_cuda_execution_device(self):
        from copy import deepcopy
        for value,device in ((1,'cuda:0'),('true','cuda:0'),(None,'cuda:0'),(True,'cpu'),(True,'cuda:1')):
            run=deepcopy(self.run);run['tool_resources']['interlv'].update(offload_between_calls=value,device=device)
            with self.subTest(value=value,device=device),self.assertRaises(ValueError):self.m.ToolResources(self.root,run)

    def test_offloaded_embedder_preserves_metadata_and_unloads_even_on_error(self):
        from types import SimpleNamespace
        wrapper=getattr(self.m,'OffloadedEmbedder',None)
        self.assertTrue(callable(wrapper),'formal-only offload wrapper missing')
        for failure in (None,'upload','encode','offload'):
            with self.subTest(failure=failure):
                events=[];metadata={'dtype':'bfloat16','attention':'sdpa','adapter_sha256':'unchanged'}
                class Model:
                    def to(self,device):
                        events.append(('to',device))
                        if (device=='cuda:0' and failure=='upload') or (device=='cpu' and failure=='offload'):
                            raise RuntimeError('synthetic '+failure)
                        return self
                def encode(items):
                    events.append(('encode',items))
                    if failure=='encode':raise RuntimeError('synthetic encode')
                    return 'synthetic-vector'
                inner=SimpleNamespace(metadata=metadata,inner=SimpleNamespace(model=Model()),encode=encode)
                embedder=wrapper(inner);self.assertIs(embedder.metadata,metadata)
                torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:events.append(('empty_cache',))))
                with patch.dict(sys.modules,{'torch':torch}),patch.object(self.m.gc,'collect',side_effect=lambda:events.append(('gc',))):
                    if failure:
                        with self.assertRaisesRegex(RuntimeError,'synthetic '+failure):embedder.encode([{'text':'synthetic'}])
                    else:self.assertEqual(embedder.encode([{'text':'synthetic'}]),'synthetic-vector')
                expected=[('to','cuda:0')]
                if failure!='upload':expected.append(('encode',[{'text':'synthetic'}]))
                expected.extend([('to','cpu'),('gc',),('empty_cache',)])
                self.assertEqual(events,expected);self.assertEqual(metadata,inner.metadata)

    def test_offload_initializes_on_cpu_and_records_cuda_policy_without_metadata_change(self):
        from types import SimpleNamespace
        self.resources.interlv.update(device='cuda:0',offload_between_calls=True)
        embedding={'model_revision':'synthetic','dimension':2,'dtype':'bfloat16','attention':'sdpa'}
        for key in ('index_dir','image_root','model_path'):(self.root/self.resources.interlv[key]).mkdir(parents=True)
        for key in ('kb_file','asset_manifest'):
            path=self.root/self.resources.interlv[key];path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{}')
        (self.root/self.resources.interlv['index_dir']/'manifest.json').write_text(json.dumps({'embedding':embedding}))
        index=SimpleNamespace(manifest={'assets':{}},embedder=None)
        encoder=SimpleNamespace(metadata=embedding)
        with patch('scripts.stage1.run_interlv_agent_smoke.index_snapshot',return_value={'synthetic':'hash'}), \
             patch('sdbench.interlv_retrieval.LocalIndex',return_value=index), \
             patch('sdbench.interlv_retrieval.QwenEmbedder',return_value=encoder) as factory, \
             patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'synthetic'}):
            _,record=self.resources._load_interlv()
        self.assertEqual(factory.call_args.kwargs['device'],'cpu')
        self.assertEqual(factory.call_args.kwargs['attention'],'sdpa')
        self.assertIs(index.embedder.metadata,embedding);self.assertEqual(record['embedding'],embedding)
        self.assertTrue(record['offload_between_calls']);self.assertEqual(record['device'],'cuda:0')
        self.assertEqual(record['idle_device'],'cpu')

    def test_swe_pin_file_drift_rejected_after_initial_load(self):
        pins=self.root/self.resources.swe['pins'];pins.parent.mkdir(parents=True)
        pins.write_text(json.dumps({'status':'complete','pins':[TASK]}))
        (self.root/self.resources.swe['tools']).mkdir(parents=True)
        with patch.object(self.m,'install_tools',return_value={}), \
             patch.object(self.m,'prepare_environment',return_value={'rootfs':'synthetic'}):
            self.resources._prepare_swe(TASK)
        pins.write_text(pins.read_text()+'\n')
        with patch.object(self.m,'install_tools',return_value={}), \
             patch.object(self.m,'prepare_environment',side_effect=AssertionError('changed pin data reused')):
            with self.assertRaises(ValueError):self.resources._prepare_swe(TASK)

    def test_interlv_schema_reveals_images_only_after_this_attempt_observation(self):
        class Index:
            manifest={'assets':{}}
            image_hashes={0:'a'*64}
            def text_search(self,query,deadline=None):return [{'row_index':0,'score':1.,'text':'evidence'}]
            def image_path(self,row):return self.path
        index=Index();index.path=self.root/'synthetic-image.png';index.path.write_bytes(b'synthetic')
        with patch.object(self.resources,'_load_interlv',return_value=(index,{})):
            first=self.resources.start_attempt('interlv-level2',{'id':1},self.workspace,self.logs)
            first.executor({'action':'local_text_search','query':'synthetic'},10)
            second=self.resources.start_attempt('interlv-level2',{'id':2},
                self.root/'outputs/tmp/smoke/attempt2/repo',self.logs)
        self.assertIn('local_image_search',[s['function']['name'] for s in first.schema_provider()])
        self.assertNotIn('local_image_search',[s['function']['name'] for s in second.schema_provider()])

    def test_interlv_shares_index_but_new_attempt_resets_handles_and_stats(self):
        class Index:
            manifest={'assets':{}}
            image_hashes={}
            def text_search(self,query,deadline=None):return [{'row_index':0,'score':1.,'text':'synthetic evidence'}]
            def image_path(self,row):return None
        index=Index()
        with patch.object(self.resources,'_load_interlv',return_value=(index,{'source':'synthetic'})) as load:
            first=self.resources.start_attempt('interlv-level2',{'id':1},self.workspace,self.logs)
            first.executor({'action':'local_text_search','query':'synthetic'},10)
            second=self.resources.start_attempt('interlv-level2',{'id':2},
                self.root/'outputs/tmp/smoke/attempt2/repo',self.logs)
        self.assertEqual(load.call_count,1)
        self.assertEqual(first.finalize()['tool_stats']['calls'],1)
        self.assertEqual(second.finalize()['tool_stats']['calls'],0)
        self.assertEqual(first.stateful.executor.max_calls,math.inf)
        self.assertNotIn('local_image_search',[s['function']['name'] for s in second.schema_provider()])
        self.assertEqual(second.finalize()['artifacts'],[])

    def test_only_archival_acknowledgement_allows_workspace_cleanup(self):
        handle=self.start_fake_swe()
        self.assertTrue(callable(getattr(handle,'mark_archived',None)),'archive acknowledgement missing')
        with self.assertRaises(RuntimeError):handle.mark_archived()
        handle._final={'artifacts':[]}
        handle.mark_archived();handle.mark_archived();handle.close()
        self.assertFalse(self.workspace.exists());self.assertFalse(handle.sandbox.home.exists())
        self.assertTrue((self.root/'fixture-rootfs/testbed/a.py').is_file())

    def test_unarchived_finalized_workspace_is_preserved_and_counted_after_resume(self):
        handle=self.start_fake_swe();handle._final={'artifacts':[]};handle.close()
        self.assertTrue(self.workspace.is_dir());self.assertTrue(handle.sandbox.home.is_dir())
        resumed=self.m.ToolResources(self.root,self.run);self.addCleanup(resumed.close)
        measure=getattr(resumed,'_attempt_bytes',None)
        self.assertTrue(callable(measure),'resumed attempt accounting missing')
        self.assertGreaterEqual(measure(),len('original\n')*2+len('# official rc\n'))

    def test_failed_identity_copy_is_registered_before_failure_and_blocks_budget(self):
        rootfs=self.fake_rootfs();receipt={**TASK,'rootfs':str(rootfs)}
        with patch.object(self.resources,'_prepare_swe',return_value=receipt), \
             patch.object(self.m.OfficialSandbox,'verify_identity',side_effect=ValueError('synthetic failure')):
            with self.assertRaisesRegex(ValueError,'synthetic failure'):
                self.resources.start_attempt('swe-bench-verified',TASK,self.workspace,self.logs)
        resumed=self.m.ToolResources(self.root,self.run);self.addCleanup(resumed.close)
        self.assertTrue(callable(getattr(resumed,'_attempt_bytes',None)),'failed copies not registered')
        self.assertGreater(resumed._attempt_bytes(),0)
        with patch.object(self.m,'Budget',side_effect=lambda:self.original_budget(cache_bytes=10,min_free_bytes=0)):
            with self.assertRaisesRegex(RuntimeError,'budget'):
                resumed._check_disk()

    def test_cleanup_refuses_replaced_workspace_symlink(self):
        handle=self.start_fake_swe();handle._final={'artifacts':[]}
        self.assertTrue(callable(getattr(handle,'mark_archived',None)),'archive acknowledgement missing')
        handle.mark_archived();moved=self.workspace.with_name('retained-repo');self.workspace.rename(moved)
        self.workspace.symlink_to(self.root/'fixture-rootfs/testbed',target_is_directory=True)
        with self.assertRaises(ValueError):handle.close()
        self.assertTrue((self.root/'fixture-rootfs/testbed/a.py').is_file())

    def test_formal_requires_nonempty_valid_resource_hashes_before_preparation(self):
        from copy import deepcopy
        good={'swe':{'pins_sha256':'a'*64},'interlv':{'input_sha256':{'manifest.json':'b'*64}}}
        for settings in ({},{'swe':good['swe']},{'interlv':good['interlv']},
                {**good,'swe':{'pins_sha256':'invalid'}},{**good,'interlv':{'input_sha256':{}}},
                {**good,'interlv':{'input_sha256':{'manifest.json':'invalid'}}}):
            run=deepcopy(self.run);run.update(run_type='formal',tool_resources=settings)
            with self.subTest(settings=settings),self.assertRaises(ValueError):self.m.ToolResources(self.root,run)

    def test_formal_hash_mismatch_rejected_before_install_or_embedder(self):
        from copy import deepcopy
        run=deepcopy(self.run);run.update(run_type='formal',tool_resources={
            'swe':{'pins_sha256':'a'*64},'interlv':{'input_sha256':{'manifest.json':'b'*64},'device':'cpu'}})
        resources=self.m.ToolResources(self.root,run);self.addCleanup(resources.close)
        pins=self.root/resources.swe['pins'];pins.parent.mkdir(parents=True)
        pins.write_text(json.dumps({'status':'complete','pins':[TASK]}))
        with self.assertRaisesRegex(ValueError,'snapshot'):resources._prepare_swe(TASK)
        for key in ('index_dir','image_root'):(self.root/resources.interlv[key]).mkdir(parents=True)
        for key in ('kb_file','asset_manifest'):
            path=self.root/resources.interlv[key];path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{}')
        with patch('scripts.stage1.run_interlv_agent_smoke.index_snapshot',return_value={'manifest.json':'c'*64}):
            with self.assertRaisesRegex(ValueError,'snapshot'):resources._load_interlv()

    def test_old_embedding_model_config_key_is_rejected(self):
        from copy import deepcopy
        run=deepcopy(self.run);run['tool_resources']['interlv']['embedding_model']='models/other'
        with self.assertRaises(ValueError):self.m.ToolResources(self.root,run)

    def test_resumed_resource_events_append_without_losing_prior_launch(self):
        self.resources._record({'kind':'synthetic_first_launch'})
        resumed=self.m.ToolResources(self.root,self.run);self.addCleanup(resumed.close)
        resumed._record({'kind':'synthetic_resumed_launch'})
        document=json.loads((self.root/self.run['run_directory']/'tool-resources.json').read_text())
        self.assertEqual([event['kind'] for event in document['events']],
                         ['synthetic_first_launch','synthetic_resumed_launch'])

    def test_resume_rejects_resource_record_owner_type_or_settings_changes(self):
        from copy import deepcopy
        self.resources._record({'kind':'synthetic_first_launch'})
        path=self.root/self.run['run_directory']/'tool-resources.json';good=json.loads(path.read_text())
        for update in ({'run_tag':'20261022-120000-other'},{'run_type':'formal'},
                       {'settings':{}},{'events':'not-a-list'}):
            path.write_text(json.dumps({**deepcopy(good),**update}))
            with self.subTest(update=update),self.assertRaises(ValueError):self.m.ToolResources(self.root,self.run)

    def test_terminate_kills_same_group_child_after_leader_exits(self):
        script='import subprocess,sys; p=subprocess.Popen([sys.executable,"-c","import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"]); print(p.pid,flush=True)'
        process=subprocess.Popen([sys.executable,'-c',script],stdout=subprocess.PIPE,text=True,start_new_session=True)
        child=int(process.stdout.readline());process.wait(timeout=3)
        def alive():
            path=Path('/proc')/str(child)/'stat'
            return path.exists() and path.read_text().split()[2]!='Z'
        try:
            self.m._terminate(process)
            until=time.monotonic()+1
            while alive() and time.monotonic()<until:time.sleep(.01)
            self.assertFalse(alive(),'child survived leader exit and group cleanup')
        finally:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            process.stdout.close()


if __name__=='__main__':unittest.main()
