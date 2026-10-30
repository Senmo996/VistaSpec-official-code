"""Synthetic CPU checks; never read benchmark questions or grading data."""
import hashlib
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TASK = {"instance_id": "sample__repo-1", "repo": "sample/repo",
        "base_commit": "a" * 40, "version": "1.0",
        "image": "swebench/sweb.eval.x86_64.sample_1776_repo-1:latest"}


class OCITest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("sdbench.swe_oci"),
                             "OCI preparation implementation is missing")
        self.m = importlib.import_module("sdbench.swe_oci")
        parent = ROOT / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent, prefix="swe-oci-test-")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def test_task_metadata_rejects_scoring_or_prompt_fields(self):
        for extra in ("problem_statement", "patch", "test_patch", "FAIL_TO_PASS"):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.m.validate_task({**TASK, extra: "never expose"})

    def test_task_identity_rejects_path_traversal_and_nonofficial_image(self):
        for update in ({"instance_id": "../escape"}, {"image": "evil/image:latest"},
                       {"base_commit": "main"}, {"image": "swebench/a:latest"}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.m.validate_task({**TASK, **update})

    def test_head_pin_preserves_tag_and_only_uses_head_for_manifest(self):
        calls = []
        class Response(io.BytesIO):
            status = 200
            def __init__(self, content, headers):
                super().__init__(content); self.headers = headers
        def opener(request, timeout):
            calls.append((request.method, request.full_url))
            if 'auth.docker.io' in request.full_url:
                return Response(b'{"token":"token"}', {})
            return Response(b'', {'Docker-Content-Digest': 'sha256:'+'b'*64,
                                  'Content-Type': self.m.IMAGE_TYPES[0]})
        client = self.m.Registry(self.m.Budget(), opener=opener)
        pin = client.pin(TASK)
        self.assertEqual(pin['source_image'], TASK['image'])
        self.assertEqual(pin['source_digest'], 'sha256:'+'b'*64)
        self.assertEqual([method for method,url in calls if '/manifests/' in url], ['HEAD'])
        self.assertNotIn('token', json.dumps(pin))

    def test_pin_rejects_missing_or_malformed_digest(self):
        for digest in ('', 'sha256:bad'):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                self.m.pin_from_headers(TASK, {'Docker-Content-Digest':digest,
                                             'Content-Type':self.m.IMAGE_TYPES[0]})

    def test_budget_tracks_bytes_and_refuses_before_limit(self):
        budget = self.m.Budget(metadata_bytes=10)
        budget.charge('metadata', 7)
        with self.assertRaises(RuntimeError): budget.charge('metadata', 4)
        self.assertEqual(budget.used['metadata'], 11)

    def test_budget_rejects_expired_deadline(self):
        budget = self.m.Budget(seconds=0)
        with self.assertRaises(TimeoutError): budget.remaining()

    def test_manifest_digest_and_platform_validation(self):
        raw = b'{"schemaVersion":2}'
        with self.assertRaises(ValueError):
            self.m.decode_manifest(raw, 'sha256:'+'0'*64)
        self.assertEqual(self.m.decode_manifest(raw, 'sha256:'+hashlib.sha256(raw).hexdigest()),
                         {'schemaVersion':2})
        with self.assertRaises(ValueError): self.m.validate_platform({'os':'linux','architecture':'arm64'})

    def fixture_layout(self, tag=None, *, omit_media_type=False):
        layout = self.path / 'oci'
        def blob(data, media):
            digest = hashlib.sha256(data).hexdigest()
            path = layout/'blobs/sha256'/digest
            path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(data)
            return {'digest':'sha256:'+digest,'size':len(data),'mediaType':media}
        config = blob(b'{"os":"linux","architecture":"amd64"}',self.m.CONFIG_TYPE)
        layer = blob(b'fake-layer', self.m.LAYER_TYPE)
        manifest = {'schemaVersion':2,'mediaType':self.m.OCI_IMAGE_TYPE,'config':config,'layers':[layer]}
        if omit_media_type: manifest.pop('mediaType')
        desc = blob(json.dumps(manifest).encode(),self.m.OCI_IMAGE_TYPE)
        desc['annotations']={'org.opencontainers.image.ref.name':tag or TASK['instance_id']}
        (layout/'index.json').write_text(json.dumps({'schemaVersion':2,'manifests':[desc]}))
        (layout/'oci-layout').write_text('{"imageLayoutVersion":"1.0.0"}')
        return layout, manifest, desc

    def test_oci_v1_manifest_may_omit_body_media_type(self):
        layout,manifest,desc=self.fixture_layout(omit_media_type=True)
        result=self.m.verify_layout(layout,TASK['instance_id'])
        self.assertEqual(result['manifest_digest'],desc['digest'])
        self.assertNotIn('mediaType',result['manifest'])

    def test_descriptor_cannot_mislabel_the_manifest_media_type(self):
        layout,manifest,desc=self.fixture_layout()
        desc['mediaType']='application/vnd.oci.image.index.v1+json'
        (layout/'index.json').write_text(json.dumps({'schemaVersion':2,'manifests':[desc]}))
        with self.assertRaisesRegex(ValueError,'manifest'):
            self.m.verify_layout(layout,TASK['instance_id'])

    def test_docker_config_conversion_preserves_oci_fields_and_source_digest(self):
        source={'architecture':'amd64','os':'linux','created':'2023-01-01T00:00:00Z',
                'config':{'Env':['A=B'],'Cmd':['bash'],'User':'','AttachStdin':False},
                'rootfs':{'type':'layers','diff_ids':['sha256:'+'a'*64]},
                'history':[{'created_by':'fixture','empty_layer':False}],
                'container_config':{'docker_only':True},'docker_version':'20.0'}
        local={'architecture':'amd64','os':'linux','created':source['created'],
               'config':{'Env':['A=B'],'Cmd':['bash']},'rootfs':source['rootfs'],
               'history':[{'created_by':'fixture'}]}
        raw=json.dumps(source).encode();target_raw=json.dumps(local).encode()
        a={'config':{'mediaType':'application/vnd.docker.container.image.v1+json',
                    'digest':'sha256:'+hashlib.sha256(raw).hexdigest(),'size':len(raw)},'layers':[]}
        b={'config':{'mediaType':self.m.CONFIG_TYPE,
                    'digest':'sha256:'+hashlib.sha256(target_raw).hexdigest(),'size':len(target_raw)},'layers':[]}
        self.m.verify_same_content(a,b,source_config_hex=raw.hex(),local_config=local)
        local['config']['Env']=['A=changed']
        with self.assertRaisesRegex(ValueError,'config'):
            self.m.verify_same_content(a,b,source_config_hex=raw.hex(),local_config=local)
        with self.assertRaises(ValueError):
            self.m.verify_same_content(a,b,source_config_hex=b'{}'.hex(),local_config=local)

    def test_layout_verifies_every_blob_and_rejects_tampering(self):
        layout, manifest, desc = self.fixture_layout()
        result = self.m.verify_layout(layout,TASK['instance_id'])
        self.assertEqual(result['manifest_digest'],desc['digest'])
        path=layout/'blobs/sha256'/manifest['layers'][0]['digest'].split(':')[1]
        path.write_bytes(b'tampered!!')
        with self.assertRaises(ValueError): self.m.verify_layout(layout,TASK['instance_id'])

    def test_layout_refuses_blob_symlink(self):
        layout, manifest, desc = self.fixture_layout()
        path=layout/'blobs/sha256'/manifest['layers'][0]['digest'].split(':')[1]
        external=self.path/'outside'; external.write_bytes(path.read_bytes())
        path.unlink(); path.symlink_to(external)
        with self.assertRaises(ValueError): self.m.verify_layout(layout,TASK['instance_id'])

    def test_shared_index_preserves_existing_tags_and_never_rebinds_them(self):
        layout, manifest, desc = self.fixture_layout()
        other={**desc,'annotations':{'org.opencontainers.image.ref.name':'other__repo-2'}}
        self.m.add_to_index(layout,other)
        self.assertEqual(len(json.loads((layout/'index.json').read_text())['manifests']),2)
        with self.assertRaises(ValueError):
            self.m.add_to_index(layout,{**desc,'digest':'sha256:'+'0'*64})

    def test_resume_download_uses_range_and_verifies_hash(self):
        data=b'abcdefghij'; target=self.path/'blob'; partial=self.path/'blob.part'
        partial.write_bytes(data[:4]); calls=[]
        class Response(io.BytesIO):
            status=206
            headers={'Content-Range':'bytes 4-9/10','Content-Length':'6'}
        def opener(request,timeout):
            calls.append(request.get_header('Range')); return Response(data[4:])
        budget=self.m.Budget(layer_bytes=10)
        self.m.download_verified('https://example.org/blob',target,
             hashlib.sha256(data).hexdigest(),len(data),budget,'layer',opener=opener)
        self.assertEqual(target.read_bytes(),data)
        self.assertEqual(calls,['bytes=4-'])
        self.assertEqual(budget.used['layer'],6)

    def test_wrong_range_or_digest_never_promoted_to_blob(self):
        class Response(io.BytesIO):
            status=206
            headers={'Content-Range':'bytes 0-4/5'}
        target=self.path/'blob'; (self.path/'blob.part').write_bytes(b'aa')
        def opener(request,timeout): return Response(b'wrong')
        with self.assertRaises(ValueError):
            self.m.download_verified('https://example.org/blob',target,'a'*64,5,
                                      self.m.Budget(), 'layer',opener=opener)
        self.assertFalse(target.exists())

    def test_unpack_argv_uses_rootless_umoci_and_refuses_overwrite(self):
        bundle=self.path/'bundle'
        argv=self.m.unpack_command('/tools/umoci',self.path/'oci',TASK['instance_id'],bundle)
        self.assertEqual(argv[:3],['/tools/umoci','unpack','--rootless'])
        bundle.mkdir()
        with self.assertRaises(FileExistsError):
            self.m.unpack_command('/tools/umoci',self.path/'oci',TASK['instance_id'],bundle)

    def test_cached_bundle_rejects_receipt_or_rootfs_inconsistency(self):
        tag=self.m.oci_tag(TASK['instance_id'])
        layout,manifest,desc=self.fixture_layout(tag)
        source_raw=json.dumps(manifest).encode()
        source_digest='sha256:'+hashlib.sha256(source_raw).hexdigest()
        pin=self.m.pin_from_headers(TASK,{'Docker-Content-Digest':source_digest,
                                        'Content-Type':self.m.OCI_IMAGE_TYPE})
        bundle=self.path/'bundles'/TASK['instance_id']
        (bundle/'rootfs/testbed').mkdir(parents=True)
        (bundle/'rootfs/opt/miniconda3').mkdir(parents=True)
        source=self.path/'sources'/f'{TASK["instance_id"]}.json';source.parent.mkdir()
        source.write_text(json.dumps({'pin':pin,'source_manifest':manifest,
              'source_manifest_hex':source_raw.hex(),'selected_manifest_digest':source_digest}))
        receipt=self.path/'receipts'/f'{TASK["instance_id"]}.json';receipt.parent.mkdir()
        record={**pin,'status':'unpacked_identity_pending','bundle':str(bundle),
                'rootfs':str(bundle/'rootfs'),'oci_layout':str(layout),'oci_tag':tag,
                'oci_manifest_digest':desc['digest'],'source_record':str(source),
                'selected_manifest_digest':source_digest}
        receipt.write_text(json.dumps(record))
        reused=self.m.prepare_environment(pin,self.path,self.path/'tools',None,
                                          self.m.Budget(min_free_bytes=0))
        self.assertEqual(reused['source_digest'],source_digest)
        for update in ({'status':'failed'},{'oci_manifest_digest':'sha256:'+'0'*64},
                       {'rootfs':str(self.path/'elsewhere')},{'bundle':str(self.path/'elsewhere')},
                       {'selected_manifest_digest':'sha256:'+'c'*64}):
            receipt.write_text(json.dumps({**record,**update}))
            with self.subTest(update=update),self.assertRaises(ValueError):
                self.m.prepare_environment(pin,self.path,self.path/'tools',None,
                                           self.m.Budget(min_free_bytes=0))
        receipt.write_text(json.dumps(record))
        (bundle/'rootfs/testbed').rmdir()
        with self.assertRaises(ValueError):
            self.m.prepare_environment(pin,self.path,self.path/'tools',None,
                                       self.m.Budget(min_free_bytes=0))
        (bundle/'rootfs/testbed').mkdir()
        # Substitute an otherwise valid OCI manifest; receipt must catch drift.
        alternate=json.dumps({**manifest,'annotations':{'changed':'yes'}}).encode()
        other_digest='sha256:'+hashlib.sha256(alternate).hexdigest()
        (layout/'blobs/sha256'/other_digest.split(':')[1]).write_bytes(alternate)
        (layout/'index.json').write_text(json.dumps({'schemaVersion':2,'manifests':[
            {**desc,'digest':other_digest,'size':len(alternate)}]}))
        with self.assertRaisesRegex(ValueError,'OCI manifest digest'):
            self.m.prepare_environment(pin,self.path,self.path/'tools',None,
                                       self.m.Budget(min_free_bytes=0))

    def test_config_platform_is_checked_before_copy(self):
        pin=self.m.pin_from_headers(TASK,{'Docker-Content-Digest':'sha256:'+'b'*64,
                                        'Content-Type':self.m.IMAGE_TYPES[0]})
        manifest={'config':{'digest':'sha256:'+'c'*64,'size':10},'layers':[]}
        class Registry:
            def manifest(self,p): return manifest,{}
            def config(self,p,descriptor,*,with_raw=False): return ({'os':'linux','architecture':'arm64'},'')
        with patch.object(self.m,'run_checked',side_effect=AssertionError('copy reached')):
            with self.assertRaises(ValueError):
                self.m.prepare_environment(pin,self.path,self.path/'tools',Registry(),
                                           self.m.Budget(min_free_bytes=0))

    def test_zero_length_partial_is_resumed_after_first_connection_failure(self):
        import urllib.error
        data=b'abc'; target=self.path/'blob'; calls=[]
        class Broken(io.BytesIO):
            status=200; headers={}
            def read(self,*a): raise urllib.error.URLError('early disconnection')
        class Response(io.BytesIO):
            status=200; headers={}
        def opener(request,timeout):
            calls.append(request)
            return Broken() if len(calls)==1 else Response(data)
        self.m.download_verified('https://example.org/blob',target,hashlib.sha256(data).hexdigest(),
                                 len(data),self.m.Budget(),'package',opener=opener)
        self.assertEqual(target.read_bytes(),data)

    def test_registry_metadata_reads_are_serialized(self):
        import threading,time
        active=0; peak=0; guard=threading.Lock()
        class Response(io.BytesIO):
            status=200;headers={}
            def read1(self,*a):
                nonlocal active,peak
                with guard: active+=1;peak=max(peak,active)
                time.sleep(.03)
                with guard: active-=1
                return super().read1(*a)
        client=self.m.Registry(self.m.Budget(),opener=lambda *a,**k:Response(b'{}'))
        threads=[threading.Thread(target=client.request,args=('https://example.org/',)) for _ in range(2)]
        for t in threads:t.start()
        for t in threads:t.join()
        self.assertEqual(peak,1)

    def test_metadata_remaining_five_never_reads_sixth_byte(self):
        responses=[]
        class Response(io.BytesIO):
            status=200;headers={}
            returned=0
            def read1(self,size):
                data=super().read1(size);self.returned+=len(data);return data
        def opener(*a,**kw):
            response=Response(b'123456');responses.append(response);return response
        budget=self.m.Budget(metadata_bytes=5)
        client=self.m.Registry(budget,opener=opener)
        with self.assertRaises(RuntimeError): client.request('https://example.org/metadata')
        self.assertEqual(budget.used['metadata'],5)
        self.assertEqual(responses[0].returned,5)
        self.assertTrue(responses[0].closed)

    def test_metadata_partial_read_exception_keeps_returned_payload_accounted(self):
        import urllib.error
        responses=[]
        class Response(io.BytesIO):
            status=200;headers={}
            reads=0
            def read1(self,size):
                self.reads+=1
                if self.reads>1: raise urllib.error.URLError('midstream failure')
                return b'123'
        def opener(*a,**kw):
            response=Response();responses.append(response);return response
        budget=self.m.Budget(metadata_bytes=20)
        client=self.m.Registry(budget,opener=opener)
        with self.assertRaises(urllib.error.URLError): client.request('https://example.org/metadata')
        self.assertEqual(budget.used['metadata'],6) # first attempt + one retry
        self.assertTrue(all(r.closed for r in responses))

    def test_metadata_content_length_exceeds_allowance_refuses_before_body(self):
        class Response(io.BytesIO):
            status=200;headers={'Content-Length':'100'}
            def read1(self,size): raise AssertionError('oversized body was read')
        budget=self.m.Budget(metadata_bytes=80)
        client=self.m.Registry(budget,opener=lambda *a,**kw:Response(b'x'*100))
        with self.assertRaises(RuntimeError):client.request('https://example.org/metadata')

    def test_layer_budget_exceeded_rejects_before_copy(self):
        pin=self.m.pin_from_headers(TASK,{'Docker-Content-Digest':'sha256:'+'b'*64,
                                        'Content-Type':self.m.IMAGE_TYPES[0]})
        manifest={'config':{'digest':'sha256:'+'c'*64,'size':10},
                  'layers':[{'digest':'sha256:'+'d'*64,'size':100}]}
        class Registry:
            def manifest(self,p): return manifest,{}
            def config(self,p,descriptor,*,with_raw=False): return ({'os':'linux','architecture':'amd64'},'')
        with patch.object(self.m,'run_checked',side_effect=AssertionError('copy reached')):
            with self.assertRaisesRegex(RuntimeError,'layer byte budget'):
                self.m.prepare_environment(pin,self.path,self.path/'tools',Registry(),
                                           self.m.Budget(min_free_bytes=0,layer_bytes=99))

    def test_unpack_failure_never_creates_receipt(self):
        layout,manifest,desc=self.fixture_layout(self.m.oci_tag(TASK['instance_id']))
        pin=self.m.pin_from_headers(TASK,{'Docker-Content-Digest':desc['digest'],
                                        'Content-Type':self.m.OCI_IMAGE_TYPE})
        class Registry:
            def manifest(self,p): return manifest,{'selected_manifest_digest':desc['digest']}
            def config(self,p,descriptor,*,with_raw=False): return ({'os':'linux','architecture':'amd64'},'')
        calls=[]
        def checked(argv,*a,**kw):
            calls.append(argv)
            if 'unpack' in argv: raise RuntimeError('synthetic unpack failure')
        with patch.object(self.m,'run_checked',side_effect=checked):
            with self.assertRaisesRegex(RuntimeError,'synthetic unpack failure'):
                self.m.prepare_environment(pin,self.path,self.path/'tools',Registry(),
                                           self.m.Budget(min_free_bytes=0))
        self.assertEqual(len(calls),2)
        self.assertFalse((self.path/'receipts'/f'{TASK["instance_id"]}.json').exists())

    def test_prepare_uses_stable_transport_tag_separate_from_instance_paths(self):
        pin=self.m.pin_from_headers(TASK,{'Docker-Content-Digest':'sha256:'+'b'*64,
                                        'Content-Type':self.m.IMAGE_TYPES[0]})
        manifest={'config':{'digest':'sha256:'+'c'*64,'size':10},'layers':[]}
        class Registry:
            def manifest(self,p):return manifest,{}
            def config(self,p,d,*,with_raw=False):return ({'os':'linux','architecture':'amd64'},'')
        expected='task-'+hashlib.sha256(TASK['instance_id'].encode()).hexdigest()
        def checked(argv,*a,**kw):
            self.assertEqual(argv[-1],f'oci:{self.path}/oci:{expected}')
            raise RuntimeError('captured safe destination')
        with patch.object(self.m,'run_checked',side_effect=checked):
            with self.assertRaisesRegex(RuntimeError,'captured safe destination'):
                self.m.prepare_environment(pin,self.path,self.path/'tools',Registry(),
                                           self.m.Budget(min_free_bytes=0))
        self.assertTrue((self.path/'sources'/f'{TASK["instance_id"]}.json').is_file())

    def test_transport_tag_is_stable_and_distinguishes_underscore_variants(self):
        self.assertTrue(hasattr(self.m,'oci_tag'),'safe OCI tag derivation missing')
        first=self.m.oci_tag('sample__repo-1');second=self.m.oci_tag('sample_repo-1')
        self.assertEqual(first,self.m.oci_tag('sample__repo-1'))
        self.assertRegex(first,r'^task-[0-9a-f]{64}$')
        self.assertNotEqual(first,second)
        with self.assertRaises(ValueError):self.m.oci_tag('../escape')

    def test_installed_skopeo_accepts_hash_tag_without_network(self):
        import subprocess
        skopeo=ROOT/'outputs/cache/swe-oci-tools/usr/bin/skopeo'
        if not skopeo.is_file():self.skipTest('project-local skopeo is not installed')
        self.assertTrue(hasattr(self.m,'oci_tag'),'safe OCI tag derivation missing')
        source=f'oci:{self.path}/absent-source:source'
        for tag,safe in ((TASK['instance_id'],False),(self.m.oci_tag(TASK['instance_id']),True)):
            result=subprocess.run([str(skopeo),'--insecure-policy','copy',source,
                                   f'oci:{self.path}/destination:{tag}'],capture_output=True,text=True,timeout=10)
            self.assertNotEqual(result.returncode,0) # The source deliberately does not exist.
            if safe:
                self.assertNotIn('Invalid destination name',result.stderr)
                self.assertIn('no such file or directory',result.stderr)
            else:self.assertIn('Invalid destination name',result.stderr)


class PreparationCLITest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.stage1.prepare_swe_oci'),
                             'archived OCI preparation entrypoint missing')
        self.m = importlib.import_module('scripts.stage1.prepare_swe_oci')
        parent = ROOT/'outputs/tmp/smoke'; parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=parent,prefix='swe-oci-cli-')
        self.addCleanup(self.temp.cleanup); self.path=Path(self.temp.name)

    def test_pin_resume_preserves_digest_and_does_not_repeat_head(self):
        pin={**TASK,'source_image':TASK['image'],'source_digest':'sha256:'+'b'*64,
             'source_reference':'docker.io/'+TASK['image'].split(':')[0]+'@sha256:'+'b'*64,
             'source_media_type':'application/vnd.docker.distribution.manifest.v2+json'}
        class Registry:
            def pin(self,task): raise AssertionError('cached pin must not be repinned')
        manifest=self.path/'pins.json'
        manifest.write_text(json.dumps({'pins':[pin]}))
        result=self.m.pin_tasks([TASK],manifest,Registry())
        self.assertEqual(result['pins'][0]['source_digest'],pin['source_digest'])
        self.assertEqual(result['pinned_count'],1)

    def test_pin_failure_is_checkpointed_and_not_marked_complete(self):
        class Registry:
            def pin(self,task): raise RuntimeError('synthetic registry failure')
        manifest=self.path/'pins.json'
        with self.assertRaises(RuntimeError): self.m.pin_tasks([TASK],manifest,Registry())
        record=json.loads(manifest.read_text())
        self.assertEqual(record['status'],'partial')
        self.assertEqual(record['pinned_count'],0)
        self.assertEqual(record['failures'][0]['instance_id'],TASK['instance_id'])

    def test_create_run_has_unique_status_and_no_download_side_effect(self):
        with patch.object(self.m,'ROOT',self.path):
            a=self.m.create_run('tools',None); b=self.m.create_run('tools',None)
        self.assertNotEqual(a['run_tag'],b['run_tag'])
        record=json.loads((self.path/a['run_json']).read_text())
        self.assertEqual(record['run_type'],'smoke')
        self.assertFalse((self.path/record['status_path']).exists())
        self.assertIn('tmux new-session',a['launch_command'])
        self.assertFalse((self.path/'outputs/cache/swe-oci-tools/tools.json').exists())

    def test_pin_requests_execute_on_main_thread_without_a_worker_queue(self):
        import threading
        calls=[]
        class Registry:
            def pin(inner,task):
                calls.append(threading.current_thread() is threading.main_thread())
                return {'instance_id':task['instance_id']}
        self.m.pin_tasks([TASK],self.path/'pins.json',Registry())
        self.assertEqual(calls,[True])

    def test_hard_deadline_interrupts_blocking_operation_and_archives_failure(self):
        import time
        with patch.object(self.m,'ROOT',self.path):
            created=self.m.create_run('tools',None)
            path=self.path/created['run_json'];config=json.loads(path.read_text())
            config['budget']['seconds']=.05;path.write_text(json.dumps(config))
            with patch.object(self.m,'install_tools',side_effect=lambda *a:time.sleep(.3)):
                code=self.m.execute(path)
        self.assertNotEqual(code,0,'blocking preparation ran beyond hard deadline and was marked passed')
        summary=json.loads((path.parent/'summary.json').read_text())
        self.assertEqual(summary['check_result'],'failed')
        self.assertEqual(summary['failure']['type'],'TimeoutError')
        self.assertIn('exit_code=1',(self.path/config['status_path']).read_text())

    def test_hard_deadline_terminates_active_tool_process(self):
        import subprocess
        core=importlib.import_module('sdbench.swe_oci')
        children=[]; original=subprocess.Popen
        def start(*a,**kw):
            process=original(*a,**kw); children.append(process); return process
        def tools(directory,budget):
            core.run_checked(['/usr/bin/python3.10','-c','import time; time.sleep(30)'],
                             budget,cache=self.path)
        with patch.object(self.m,'ROOT',self.path):
            created=self.m.create_run('tools',None);path=self.path/created['run_json']
            config=json.loads(path.read_text());config['budget']['seconds']=.1
            config['budget']['min_free_bytes']=0;path.write_text(json.dumps(config))
            with patch.object(self.m,'install_tools',side_effect=tools),patch.object(core.subprocess,'Popen',side_effect=start):
                code=self.m.execute(path)
        self.assertEqual(code,1)
        self.assertEqual(len(children),1)
        self.assertIsNotNone(children[0].poll(),'timed-out tool process was leaked')

    def test_sighup_cancels_tool_and_archives_status_then_restores_handler(self):
        import signal,subprocess
        core=importlib.import_module('sdbench.swe_oci')
        children=[]; original=subprocess.Popen; uncaught=[]
        previous=lambda signum,frame:uncaught.append(signum)
        saved=signal.signal(signal.SIGHUP,previous)
        self.addCleanup(signal.signal,signal.SIGHUP,saved)
        def start(*a,**kw):
            process=original(*a,**kw);children.append(process);return process
        def tools(directory,budget):
            core.run_checked(['/usr/bin/python3.10','-c',
                'import os,signal,time; time.sleep(.07); os.kill(os.getppid(),signal.SIGHUP); time.sleep(.4)'],
                budget,cache=self.path)
        with patch.object(self.m,'ROOT',self.path):
            created=self.m.create_run('tools',None);path=self.path/created['run_json']
            config=json.loads(path.read_text());config['budget']['min_free_bytes']=0
            path.write_text(json.dumps(config))
            with patch.object(self.m,'install_tools',side_effect=tools),patch.object(core.subprocess,'Popen',side_effect=start):
                code=self.m.execute(path)
        self.assertEqual(code,130,'SIGHUP bypassed cancellation')
        self.assertEqual(uncaught,[])
        self.assertIs(signal.getsignal(signal.SIGHUP),previous)
        self.assertEqual(len(children),1)
        self.assertIsNotNone(children[0].poll(),'SIGHUP left the tool alive')
        self.assertLess(children[0].returncode,0,'tool finished normally instead of being terminated')
        summary=json.loads((path.parent/'summary.json').read_text())
        self.assertEqual(summary['failure']['type'],'KeyboardInterrupt')
        self.assertEqual(summary['check_result'],'failed')
        self.assertIn('exit_code=130',(self.path/config['status_path']).read_text())


class PollSignalTest(unittest.TestCase):
    def test_cancellation_after_waitpid_lock_acquire_does_not_leak_lock(self):
        import inspect, os, signal, subprocess, sys
        from sdbench import swe_oci
        lines, start=inspect.getsourcelines(subprocess.Popen._internal_poll)
        # Inject exactly after acquire succeeded, before the original try block.
        point=start+next(i for i,line in enumerate(lines) if line.strip()=='try:')
        for sig, kind in ((signal.SIGHUP,KeyboardInterrupt),(signal.SIGALRM,TimeoutError)):
            child=subprocess.Popen(['/usr/bin/sleep','10'],start_new_session=True)
            fired=[]
            def handler(signum,frame): raise kind('synthetic cancellation')
            saved=signal.signal(sig,handler)
            def trace(frame,event,arg):
                if event=='line' and frame.f_code is subprocess.Popen._internal_poll.__code__ and frame.f_lineno==point and not fired:
                    fired.append(True);os.kill(os.getpid(),sig)
                return trace
            try:
                sys.settrace(trace)
                with self.assertRaises(kind): swe_oci.poll_uninterrupted(child)
                sys.settrace(None)
                self.assertTrue(fired)
                self.assertFalse(child._waitpid_lock.locked())
            finally:
                sys.settrace(None);signal.signal(sig,saved)
                # Test-only recovery keeps a RED result from hanging the suite.
                if child._waitpid_lock.locked(): child._waitpid_lock.release()
                try: os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                child.wait(timeout=3)


if __name__ == '__main__': unittest.main()
