"""Synthetic CPU-only MMBC driver contracts; no original tasks or network."""
import base64
from copy import deepcopy
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import re
import signal
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class DriverTest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.find_spec('scripts.stage1.run_mmbrowsecomp_agent_smoke')
        self.assertIsNotNone(spec, 'MMBC real Agent entrypoint must exist')
        self.driver = importlib.import_module('scripts.stage1.run_mmbrowsecomp_agent_smoke')
        self.core = importlib.import_module('sdbench.mmbc_agent')
        parent = ROOT / 'outputs/tmp/smoke'
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='mmbc-driver-cpu-', dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.fixture()

    def write(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) if not isinstance(value, str) else value)
        return path

    def fixture(self, backend='gemma'):
        from PIL import Image
        c = self.core
        self.write(c.PROTOCOL, 'synthetic protocol')
        image = self.root / 'third_party/MM-BrowseComp/MMBC_images/initial.png'
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (3, 4), 'red').save(image)
        key = hashlib.sha256(b'synthetic-key').digest()
        question = b'SYNTHETIC USER QUESTION'
        row = {'id': 'synthetic-dev', 'question': base64.b64encode(bytes(
            x ^ key[i % len(key)] for i, x in enumerate(question))).decode(),
            'canary': 'synthetic-key', 'images': [
                'https://raw.githubusercontent.com/MMBrowseComp/MM-BrowseComp/refs/heads/main/MMBC_images/initial.png'],
            'answer': 'PRIVATE_ANSWER', 'checklist': ['PRIVATE_CHECK'], 'source': 'PRIVATE_SOURCE'}
        self.write(c.DATASET, json.dumps(row) + '\n')
        self.dataset_patch = patch.object(c, 'DATASET_SHA256', c.sha256(self.root / c.DATASET))
        self.dataset_patch.start(); self.addCleanup(self.dataset_patch.stop)
        evidence = self.write('reviews/synthetic.txt', 'synthetic review evidence')
        ref = {'path': str(evidence.relative_to(self.root)), 'sha256': c.sha256(evidence)}
        self.manifest = {'schema_version': 1, 'status': 'frozen', 'rule_version': 'v0.2',
            'protocol_path': str(c.PROTOCOL), 'protocol_sha256': c.sha256(self.root / c.PROTOCOL),
            'dataset_path': str(c.DATASET), 'dataset_sha256': c.sha256(self.root / c.DATASET),
            'dataset_revision': c.REVISION, 'dev_task_ids': ['synthetic-dev'], 'formal_task_ids': [],
            'reviews': [{'task_id': 'synthetic-dev', 'split': 'dev', 'eligible': True,
                'external_image_required': True, 'text_only_insufficient': True,
                'independent_external_images_min': 1,
                'video_required': False, 'image_item_count': 2, 'checklist_count': 3,
                'image_ratio': 2/3, 'mapping_status': 'verified', 'source_availability': 'available',
                'source_checked_at': '2026-10-21T00:00:00+08:00',
                'review_evidence': ref, 'source_evidence': ref}]}
        self.manifest_path = self.write('reviews/frozen.json', self.manifest)
        self.config = {'backend': backend, 'method': 'ar', 'model_id': 'synthetic-local',
            'target_path': 'models/local', 'target_revision': 'synthetic-revision', 'device': 'cuda:0',
            'dtype': 'float16' if backend == 'gemma' else 'float32',
            'attention': 'eager', 'max_context_tokens': 4096}
        if backend == 'gemma': self.config['vision_dtype'] = 'bfloat16'
        else:
            package='third_party/ViSpec/vispec' if backend=='qwen-vispec' else 'third_party/HiViS/hivis'
            entry='spec_model_ours.py' if backend=='qwen-vispec' else 'model_hivis.py'
            utils='utils.py' if backend=='qwen-vispec' else 'utils_hivis.py'
            for relative in ['__init__.py','model/__init__.py','model/'+entry,
                             'model/'+utils,'model/kv_cache.py','nested/helpers.py']:
                self.write(package+'/'+relative,'synthetic upstream source')
        name = {'gemma':'gemma-ar','qwen-vispec':'qwen-ar-vispec','qwen-hivis':'qwen-ar-hivis'}[backend]
        matrix = 'outputs/experiments/smoke/decode-consistency/synthetic-matrix'
        self.config_path = self.write(f'{matrix}/{name}.config.json', self.config)
        status = self.write(f'outputs/logs/eval/smoke/synthetic-{name}.status', {'exit_code': 0})
        output = self.write(f'{matrix}/results/{name}.jsonl', '{}\n')
        worker = {'name': name, 'python': f'envs/{backend}/bin/python', 'config': self.config,
                  'status': str(status.relative_to(self.root))}
        self.write(f'{matrix}/run.json', {'run_type':'smoke','workers':[worker]})
        self.write(f'{matrix}/summary.json', {'status':'passed','exit_code':0,'workers':[
            {'name':name,'exit_code':0,'status_file':worker['status'],
             'output':str(output.relative_to(self.root))}]})
        (self.root / 'models/local').mkdir(parents=True, exist_ok=True)
        for path in [f'envs/{backend}/bin/python', 'envs/gemma/bin/python', *c.CODE_PATHS]:
            self.write(path, 'synthetic source')

    def prepare(self, **kw):
        return self.driver.prepare(root=self.root, manifest_path=self.manifest_path,
            task_id='synthetic-dev', config_path=self.config_path, gpu_uuid='GPU-synthetic',
            minimum_free_mib=100, proxy_dns_hosts=['cn.bing.com'], **kw)

    def test_prepare_is_private_prompt_isolated_and_preserves_precision(self):
        old = os.umask(0o022); os.umask(old)
        run_dir = self.prepare()
        run = json.loads((run_dir / 'run.json').read_text())
        initial = (run_dir / 'initial-request.json').read_text()
        self.assertIn('SYNTHETIC USER QUESTION', initial)
        for forbidden in ['PRIVATE_ANSWER','PRIVATE_CHECK','PRIVATE_SOURCE','synthetic review evidence']:
            self.assertNotIn(forbidden, initial)
        config = json.loads((run_dir / 'ar.config.json').read_text())
        self.assertEqual(config, {**self.config, 'max_context_tokens':8192})
        self.assertEqual(run['worker_python'], 'envs/gemma/bin/python')
        self.assertEqual(run['budget'], self.core.BUDGET)
        self.assertEqual(run['budget'].get('max_agent_trajectories'), 6)
        self.assertIn('maximum of 6 SWE/MMBC trajectories',
                      (run_dir.parent / 'README.md').read_text())
        self.assertEqual(run.get('search_providers'),
                         {'search_web':'duckduckgo-lite','search_images':'bing'})
        self.assertIn('sdbench/duckduckgo_search.py', run['code_sha256'])
        self.assertFalse((run_dir / 'execution-reservation.json').exists())
        self.assertIn('scripts/launch_job.sh', (run_dir / 'launch.sh').read_text())
        self.assertTrue(run['launcher_log'].startswith('outputs/logs/eval/smoke/'))
        for p in run_dir.rglob('*'):
            self.assertEqual(p.stat().st_mode & 0o077, 0)
        actual = os.umask(old); os.umask(actual)
        self.assertEqual(actual, old)

    def test_prepared_first_model_request_has_schema_without_copyable_dummy_actions(self):
        run_dir = self.prepare()
        initial = json.loads((run_dir / 'initial-request.json').read_text())
        self.assertEqual(self.runtime(run_dir), 0)
        requests = [json.loads(line) for line in
                    (run_dir / 'results/requests.jsonl').read_text().splitlines()]
        first = requests[0]
        self.assertEqual(first['messages'][0]['role'], 'system')
        instructions = first['messages'][0]['content']
        self.assertNotRegex(instructions, r'https?://[^\s\"\'<>]+')
        # Concrete JSON examples can be copied as actions even when their values
        # are merely documentation. The model should receive parameter types.
        decoder = json.JSONDecoder()
        for offset, character in enumerate(instructions):
            if character != '{':
                continue
            try:
                value, _ = decoder.raw_decode(instructions[offset:])
            except ValueError:
                continue
            self.assertFalse(isinstance(value, dict) and 'action' in value,
                             'instructions contain a copyable JSON action')
        schemas = dict(re.findall(r'^- "([a-z_]+)": (.+)$', instructions, re.M))
        expected = {
            'search_web': {'action': 'string', 'query': 'string'},
            'search_images': {'action': 'string', 'query': 'string'},
            'visit_page': {'action': 'string', 'url': 'string'},
            'view_image': {'action': 'string', 'url': 'string'},
            'view_pdf_page': {'action': 'string', 'url': 'string', 'page': 'integer'},
            'finish': {'action': 'string', 'answer': 'string'},
        }
        self.assertEqual(set(schemas), set(expected))
        for action, fields in expected.items():
            with self.subTest(action=action):
                self.assertEqual(dict(re.findall(r'"([a-z_]+)" \((string|integer)\b',
                                                 schemas[action])), fields)
        # Exercise the actual prepared driver path, including its system-message
        # injection, while preserving the original input and scoring isolation.
        self.assertEqual(first['messages'][1:], initial['messages'])
        self.assertEqual(len(initial['messages']), 1)
        content = first['messages'][1]['content']
        self.assertEqual([block['text'] for block in content if block['type'] == 'text'],
                         ['SYNTHETIC USER QUESTION'])
        self.assertEqual([block['path'] for block in content if block['type'] == 'image'],
                         [str(self.root / 'third_party/MM-BrowseComp/MMBC_images/initial.png')])
        serialized = json.dumps(first)
        for forbidden in ['PRIVATE_ANSWER', 'PRIVATE_CHECK', 'PRIVATE_SOURCE',
                          'synthetic review evidence']:
            self.assertNotIn(forbidden, serialized)

    def test_provisional_rejected_before_any_resource_access(self):
        self.manifest['status'] = 'provisional'
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.config_path.unlink()
        with self.assertRaisesRegex(ValueError, 'frozen'):
            self.prepare()

    def test_formal_overlap_unknown_and_review_failures_rejected(self):
        for mutate in [lambda m:m.update(formal_task_ids=['synthetic-dev']),
                       lambda m:m.update(dev_task_ids=['unknown']),
                       lambda m:m['reviews'][0].update(eligible=False),
                       lambda m:m['reviews'][0].update(independent_external_images_min=0),
                       lambda m:m['reviews'][0].update(source_checked_at='2026-10-21'),
                       lambda m:m['reviews'][0]['review_evidence'].update(sha256='0'*64)]:
            m=deepcopy(self.manifest); mutate(m); self.manifest_path.write_text(json.dumps(m))
            with self.assertRaises(ValueError): self.prepare()
        self.manifest_path.write_text(json.dumps(self.manifest))

    def test_v02_accepts_one_or_two_required_external_images(self):
        for minimum in [1, 2]:
            with self.subTest(minimum=minimum):
                manifest=deepcopy(self.manifest)
                manifest['reviews'][0]['independent_external_images_min']=minimum
                self.manifest_path.write_text(json.dumps(manifest))
                initial,inputs,images=self.core.validate_frozen(
                    self.root,self.manifest_path,'synthetic-dev')
                self.assertEqual(initial['request_id'],'mmbrowsecomp-dev:synthetic-dev:0')
                self.assertIn(str(self.core.PROTOCOL),inputs)
                self.assertEqual(len(images),1)

    def test_v01_rejected_even_with_current_protocol_and_complete_reviews(self):
        manifest=deepcopy(self.manifest);manifest['rule_version']='v0.1'
        manifest['reviews'][0]['independent_external_images_min']=2
        self.manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'only approved rule v0.2'):
            self.prepare()

    def test_text_only_insufficient_is_required_and_strict_true(self):
        for value in [None,False,0,1,'true',[],{}]:
            with self.subTest(value=value):
                manifest=deepcopy(self.manifest)
                if value is None:manifest['reviews'][0].pop('text_only_insufficient')
                else:manifest['reviews'][0]['text_only_insufficient']=value
                self.manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError,'manual review eligibility'):
                    self.prepare()

    def test_v02_external_image_requirement_remains_strict_true(self):
        for value in [None,False,0,1,'true']:
            with self.subTest(value=value):
                manifest=deepcopy(self.manifest)
                if value is None:manifest['reviews'][0].pop('external_image_required')
                else:manifest['reviews'][0]['external_image_required']=value
                self.manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError,'manual review eligibility'):
                    self.prepare()

    def test_v02_external_image_minimum_requires_positive_strict_integer(self):
        for value in [None,0,-1,True,False,1.0,'1']:
            with self.subTest(value=value):
                manifest=deepcopy(self.manifest)
                if value is None:manifest['reviews'][0].pop('independent_external_images_min')
                else:manifest['reviews'][0]['independent_external_images_min']=value
                self.manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError,'manual review counts.*v0.2'):
                    self.prepare()

    def test_v02_keeps_checklist_counts_and_agreed_image_ratio(self):
        for changes in [{'image_item_count':1,'checklist_count':2,'image_ratio':0.5},
                        {'image_item_count':1,'checklist_count':1,'image_ratio':1},
                        {'image_item_count':2,'checklist_count':4,'image_ratio':0.5},
                        {'image_ratio':0.6}]:
            with self.subTest(changes=changes):
                manifest=deepcopy(self.manifest);manifest['reviews'][0].update(changes)
                self.manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError,'manual review (counts|image ratio)'):
                    self.prepare()

    def test_hash_and_paths_rejected(self):
        self.write(self.core.PROTOCOL, 'drift')
        with self.assertRaises(ValueError): self.prepare()

    def test_qwen_interpreters_are_explicit(self):
        for backend in ['qwen-vispec','qwen-hivis']:
            self.fixture(backend)
            run_dir=self.prepare(); run=json.loads((run_dir/'run.json').read_text())
            self.assertEqual(run['worker_python'],f'envs/{backend}/bin/python')
            self.assertEqual(run['config_snapshot']['dtype'],'float32')

    def test_resource_and_archive_validation(self):
        for minimum in [0, -1, True, float('inf')]:
            with self.assertRaises(ValueError):
                self.driver.prepare(root=self.root,manifest_path=self.manifest_path,
                    task_id='synthetic-dev',config_path=self.config_path,gpu_uuid='GPU-synthetic',
                    minimum_free_mib=minimum,proxy_dns_hosts=[])
        summary=self.config_path.parent/'summary.json'
        summary.write_text('{"status":"failed"}')
        with self.assertRaises(ValueError): self.prepare()

    def runtime(self, run_dir, actions=None, *, fail_warmup=False, interrupt=False,
                worker_code=0, image_color='blue', image_size=(5,6), fail_tools=False,
                close_failure=False, corrupt_image=False, post_wait=None):
        from PIL import Image
        core=self.core
        class Tokenizer:
            def decode(self, ids, **kw): return actions[ids[0]-1] if ids else ''
        actions = actions or ['{"action":"view_image","url":"https://example.com/image"}',
                              '{"action":"finish","answer":"synthetic answer"}']
        class Client:
            request_timeout=300; returncode=None; command=['fake-worker'];worker_session='synthetic'
            def __init__(self, **kwargs): self.kw=kwargs; self.n=0; self.closed=False
            def __enter__(self):
                Path(self.kw['output_path']).touch(); return self
            def send(self, request):
                if request['generation']['max_new_tokens']==0:
                    if fail_warmup: raise RuntimeError('sensitive warmup error')
                    ids=[]
                else:
                    if interrupt: raise KeyboardInterrupt('private interruption')
                    self.n+=1; ids=[self.n,99]
                record={'response':{'output_token_ids':ids,'output_text':'RAW MUST REMAIN',
                    'metadata':{'comparison':{'resolved_generation':{'eos_token_ids':[99]}}},
                    'timings':{'worker_seconds':0.01}},'cycles':[{'raw':'unchanged'}]}
                with Path(self.kw['output_path']).open('a') as f:f.write(json.dumps(record)+'\n')
                return record
            def close(self, **kw):
                self.closed=True; self.returncode=worker_code
                if close_failure: raise RuntimeError('synthetic cleanup failure')
                return worker_code
        class Web:
            def __init__(self, directory, **kwargs):
                self.directory=Path(directory);self.n=0;self.kw=kwargs
            @property
            def stats(self): return {'calls':self.n,'bytes_downloaded':0,'failed_calls':0}
            def __call__(self, action, remaining):
                self.n+=1
                if fail_tools:return {'exit_code':1,'error_type':'SyntheticFailure','content':'failed'}
                if action['action']!='view_image':
                    from urllib.parse import urlsplit
                    endpoint=urlsplit(action['url'])
                    html=("<a class='iusc' m='"+json.dumps({'murl':'https://example.com/image','purl':'https://example.com/page','t':'Synthetic'})+"'></a>"
                          if endpoint.path.startswith('/images') else
                          '<table><tr><td><a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&amp;rut=synthetic">Synthetic</a></td></tr>'
                          '<tr><td class="result-snippet">Snippet</td></tr></table>')
                    path=self.directory/f'{self.n}.html';path.write_text(html)
                    return {'exit_code':0,'content':'Synthetic page','http_status':200,
                            'content_type':'text/html','decoded_path':str(path),
                            'decoded_bytes':path.stat().st_size,'decoded_sha256':core.sha256(path)}
                path=self.directory/f'{self.n}.png';Image.new('RGB',image_size,image_color).save(path)
                digest=core.sha256(path)
                return {'exit_code':0,'content':[{'type':'image','path':str(path)}],
                    'decoded_path':str(path),'decoded_sha256':digest,'image_sha256':('0'*64 if corrupt_image else digest),
                    'decoded_bytes':path.stat().st_size,'width':image_size[0],'height':image_size[1]}
        self.clients=[]
        def client_factory(**kw):
            client=Client(**kw);self.clients.append(client);return client
        return self.driver.run_prepared(run_dir,root=self.root,client_factory=client_factory,
            tokenizer_loader=lambda p:Tokenizer(), web_factory=Web,
            gpu_wait=lambda *a:(post_wait() if post_wait else 1000))

    def test_actual_run_agent_image_followup_and_raw_worker_unchanged(self):
        run_dir=self.prepare(); code=self.runtime(run_dir)
        self.assertEqual(code,0)
        summary=json.loads((run_dir/'summary.json').read_text())
        self.assertEqual(summary['status'],'passed')
        self.assertEqual(summary['image_followup_turns'],1)
        self.assertEqual(summary['unique_new_payload_images'],1)
        requests=[json.loads(x) for x in (run_dir/'results/requests.jsonl').read_text().splitlines()]
        self.assertEqual(len(requests),2)
        self.assertEqual([m['role'] for m in requests[1]['messages']],['system','user','assistant','tool'])
        self.assertIn('"output_text": "RAW MUST REMAIN"',(run_dir/'results/worker.jsonl').read_text())
        self.assertTrue(self.clients[0].closed)
        self.assertTrue((run_dir/'execution-reservation.json').exists())

    def test_initial_image_payload_does_not_count_as_new(self):
        run_dir=self.prepare();self.assertEqual(self.runtime(run_dir,image_color='red',image_size=(3,4)),1)
        summary=json.loads((run_dir/'summary.json').read_text())
        self.assertEqual(summary['unique_new_payload_images'],0)

    def test_repeated_image_and_download_without_followup_do_not_pass(self):
        run_dir=self.prepare()
        action='{"action":"view_image","url":"https://example.com/image"}'
        self.assertEqual(self.runtime(run_dir,actions=[action]*8),1)
        summary=json.loads((run_dir/'summary.json').read_text())
        # Third view is rejected; therefore a run with errors cannot pass.
        self.assertGreater(summary['agent']['tool_errors'],0)

    def test_oversized_image_evidence_preserved_without_model_block(self):
        run_dir=self.prepare();self.assertEqual(self.runtime(run_dir,image_size=(1500,1500)),1)
        events=[json.loads(x) for x in (run_dir/'results/events.jsonl').read_text().splitlines()]
        tool=next(e for e in events if e['kind']=='tool')
        self.assertEqual(tool['observation']['error_type'],'ImageLimitError')
        self.assertTrue(Path(tool['observation']['decoded_path']).exists())
        self.assertIsInstance(tool['observation']['content'],str)

    def test_drift_rejected_before_reservation_or_gpu(self):
        run_dir=self.prepare(); self.write(self.core.DATASET,'changed')
        with patch.object(self.driver,'wait_gpu',side_effect=AssertionError('must not wait')):
            self.assertEqual(self.runtime(run_dir),1)
        self.assertFalse((run_dir/'execution-reservation.json').exists())
        self.assertEqual(json.loads((run_dir/'summary.json').read_text())['status'],'failed')

    def test_sixth_combined_attempt_is_consumed_even_on_failure_and_seventh_refused(self):
        history=[]
        for i in range(3):
            history.append(self.write(f'outputs/experiments/smoke/swe-agent/synthetic-{i}/run.json',
                                      {'mode':'real_agent'}))
        for i in range(2):
            history.append(self.write(self.core.TOPIC/f'synthetic-{i}/execution-reservation.json',
                                      {'maximum':5,'automatic_restart':False}))
        original={p:p.read_bytes() for p in history}
        sixth=self.prepare(); seventh=self.prepare()
        self.assertEqual(len(list(sixth.parent.glob('*/execution-reservation.json'))),2)
        self.assertEqual(self.runtime(sixth,fail_warmup=True),1)
        self.assertEqual(len(self.clients),1)
        reservation=json.loads((sixth/'execution-reservation.json').read_text())
        self.assertEqual(reservation['maximum'],6)
        self.assertEqual(reservation['swe_runs'],3)
        self.assertEqual(reservation['prior_mmbc_reservations'],2)
        self.assertIs(reservation['automatic_restart'],False)
        before=(sixth/'summary.json').read_bytes()
        with self.assertRaises(FileExistsError):self.runtime(sixth)
        self.assertEqual((sixth/'summary.json').read_bytes(),before)
        self.assertEqual(self.runtime(seventh),1)
        self.assertFalse(self.clients)
        self.assertFalse((seventh/'execution-reservation.json').exists())
        self.assertEqual({p:p.read_bytes() for p in history},original)

    def test_prepared_combined_budget_tampering_rejected_before_reservation(self):
        for maximum in [None,5,7]:
            with self.subTest(maximum=maximum):
                run_dir=self.prepare()
                run=json.loads((run_dir/'run.json').read_text())
                if maximum is None:run['budget'].pop('max_agent_trajectories',None)
                else:run['budget']['max_agent_trajectories']=maximum
                (run_dir/'run.json').write_text(json.dumps(run))
                self.assertEqual(self.runtime(run_dir),1)
                self.assertFalse(self.clients)
                self.assertFalse((run_dir/'execution-reservation.json').exists())

    def test_warmup_worker_failure_and_interrupt_finalize(self):
        for options in [{'fail_warmup':True},{'worker_code':9},{'interrupt':True}]:
            run_dir=self.prepare(); code=self.runtime(run_dir,**options)
            self.assertNotEqual(code,0)
            summary=json.loads((run_dir/'summary.json').read_text())
            self.assertEqual(summary['status'],'failed')
            self.assertTrue(self.clients[0].closed)
            if options.get('interrupt'):
                self.assertEqual(summary['agent']['model_attempts'],1)
                self.assertEqual(summary['agent']['model_turns'],0)

    def test_process_environment_and_signal_handlers_restored(self):
        run_dir=self.prepare(); env=dict(os.environ)
        signals={s:signal.getsignal(s) for s in [signal.SIGALRM,signal.SIGTERM,signal.SIGHUP,signal.SIGINT]}
        self.runtime(run_dir)
        self.assertEqual(dict(os.environ),env)
        self.assertEqual({s:signal.getsignal(s) for s in signals},signals)


    def test_all_four_actions_use_real_search_parser_and_shared_web(self):
        actions=['{"action":"search_web","query":"synthetic"}',
                 '{"action":"visit_page","url":"https://example.com/page"}',
                 '{"action":"search_images","query":"synthetic"}',
                 '{"action":"view_image","url":"https://example.com/image"}',
                 '{"action":"finish","answer":"synthetic"}']
        run_dir=self.prepare();self.assertEqual(self.runtime(run_dir,actions=actions),0)
        summary=json.loads((run_dir/'summary.json').read_text())
        self.assertEqual(summary['tool_stats']['calls'],4)
        self.assertEqual(summary['agent']['model_turns'],5)
        self.assertEqual(summary['agent']['tool_errors'],0)
        self.assertEqual(summary['accepted_new_payload_images'],1)
        self.assertEqual(summary['delivered_new_payload_images'],1)
        events=[json.loads(line) for line in (run_dir/'results/events.jsonl').read_text().splitlines()]
        searches={event['action']['action']:event['observation'] for event in events
                  if event['kind']=='tool' and event['action']['action'].startswith('search_')}
        self.assertEqual(searches['search_web']['provider'],'duckduckgo-lite')
        self.assertTrue(searches['search_web']['endpoint'].startswith('https://lite.duckduckgo.com/lite/?'))
        self.assertEqual(searches['search_web']['results'][0]['url'],'https://example.com/page')
        self.assertEqual(searches['search_images']['provider'],'bing')
        self.assertTrue(searches['search_images']['endpoint'].startswith('https://cn.bing.com/images/search?'))

    def test_download_at_turn_limit_without_successful_followup_fails(self):
        actions=['{"action":"visit_page","url":"https://example.com/page"}']*7
        actions+=['{"action":"view_image","url":"https://example.com/image"}']
        run_dir=self.prepare();self.assertEqual(self.runtime(run_dir,actions=actions),1)
        summary=json.loads((run_dir/'summary.json').read_text())
        self.assertEqual(summary['unique_new_payload_images'],1)
        self.assertEqual(summary['accepted_new_payload_images'],1)
        self.assertEqual(summary['delivered_new_payload_images'],0)
        self.assertEqual(summary['image_followup_turns'],0)

    def test_repeated_download_counts_one_new_payload(self):
        actions=['{"action":"view_image","url":"https://example.com/image"}']*2
        actions+=['{"action":"finish","answer":"synthetic"}']
        run_dir=self.prepare();self.assertEqual(self.runtime(run_dir,actions=actions),0)
        summary=json.loads((run_dir/'summary.json').read_text())
        self.assertEqual(summary['downloaded_images'],2)
        self.assertEqual(summary['unique_new_payload_images'],1)
        self.assertEqual(summary['accepted_new_payload_images'],1)
        self.assertEqual(summary['delivered_new_payload_images'],1)

    def test_failed_download_or_false_archive_hash_does_not_pass(self):
        for options in [{'fail_tools':True},{'corrupt_image':True}]:
            run_dir=self.prepare();self.assertEqual(self.runtime(run_dir,**options),1)
            summary=json.loads((run_dir/'summary.json').read_text())
            self.assertEqual(summary['delivered_new_payload_images'],0)
            self.assertGreater(summary['agent']['tool_errors'],0)

    def test_oversized_download_is_distinct_from_accepted_observation(self):
        run_dir=self.prepare();self.runtime(run_dir,image_size=(1500,1500))
        summary=json.loads((run_dir/'summary.json').read_text())
        self.assertEqual(summary['unique_new_payload_images'],1)
        self.assertEqual(summary['accepted_new_payload_images'],0)
        self.assertEqual(summary['delivered_new_payload_images'],0)

    def test_source_drift_after_gpu_wait_stops_before_worker(self):
        run_dir=self.prepare()
        self.assertEqual(self.runtime(run_dir,post_wait=lambda:self.write(self.core.PROTOCOL,'drift')),1)
        self.assertFalse(self.clients)
        self.assertTrue((run_dir/'execution-reservation.json').exists())

    def test_cleanup_failure_preserves_partial_counts_and_worker_status(self):
        run_dir=self.prepare();self.assertEqual(self.runtime(run_dir,close_failure=True),1)
        summary=json.loads((run_dir/'summary.json').read_text())
        self.assertEqual(summary['agent']['model_turns'],2)
        run=json.loads((run_dir/'run.json').read_text())
        self.assertTrue((self.root/run['worker_status']).is_file())

    def test_archive_output_and_current_precision_are_required(self):
        config=deepcopy(self.config);config['dtype']='bfloat16'
        self.config_path.write_text(json.dumps(config))
        archive=self.config_path.parent/'run.json'
        run=json.loads(archive.read_text());run['workers'][0]['config']=config
        archive.write_text(json.dumps(run))
        with self.assertRaises(ValueError):self.prepare()

    def test_gemma_fp32_requires_passed_matching_archived_worker_evidence(self):
        config={**self.config,'dtype':'float32'}
        self.config_path.write_text(json.dumps(config))
        archive=self.config_path.parent/'run.json'
        run=json.loads(archive.read_text());run['workers'][0]['config']=config
        archive.write_text(json.dumps(run))
        validated,python,_=self.core.validate_config(self.root,self.config_path)
        self.assertEqual(validated,{**config,'max_context_tokens':8192})
        self.assertEqual(python,'envs/gemma/bin/python')

        summary=self.config_path.parent/'summary.json'
        status=self.root/run['workers'][0]['status']
        output=self.config_path.parent/'results/gemma-ar.jsonl'
        def stale_config():
            stale=deepcopy(run);stale['workers'][0]['config']['dtype']='float16'
            archive.write_text(json.dumps(stale))
        def failed_summary():
            value=json.loads(summary.read_text());value['status']='failed';value['exit_code']=1
            summary.write_text(json.dumps(value))
        def failed_worker():
            value=json.loads(summary.read_text());value['workers'][0]['exit_code']=1
            summary.write_text(json.dumps(value))
        originals={path:path.read_bytes() for path in (archive,summary,status,output)}
        for name,mutate in [('stale config',stale_config),('failed summary',failed_summary),
                ('failed worker',failed_worker),('failed status',lambda:status.write_text('{"exit_code":1}')),
                ('empty output',lambda:output.write_text(''))]:
            with self.subTest(name=name):
                mutate()
                try:
                    with self.assertRaises(ValueError):self.core.validate_config(self.root,self.config_path)
                finally:
                    for path,content in originals.items():path.write_bytes(content)

    def test_gemma_fp32_still_requires_bf16_vision(self):
        for vision in (None,'float16','float32'):
            with self.subTest(vision=vision):
                config={**self.config,'dtype':'float32','vision_dtype':vision}
                self.config_path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError,'precision'):
                    self.core.validate_config(self.root,self.config_path)

    def test_tampered_launcher_path_cannot_write_elsewhere(self):
        run_dir=self.prepare();run=json.loads((run_dir/'run.json').read_text())
        run['launch_id']='../../../../reviews/escape'
        (run_dir/'run.json').write_text(json.dumps(run))
        with self.assertRaises(ValueError):self.runtime(run_dir)
        self.assertFalse((self.root/'reviews/escape.worker.status.json').exists())

    def test_duplicate_execution_marker_refuses_concurrent_run(self):
        run_dir=self.prepare();(run_dir/'execution-attempt.lock').touch()
        with self.assertRaises(FileExistsError):self.runtime(run_dir)
        self.assertFalse((run_dir/'summary.json').exists())


    def test_direct_gpu_wait_deadline_is_bounded_and_finalized(self):
        with patch.dict(self.core.BUDGET,{'driver_seconds':0.15,'gpu_wait_seconds':0.03}):
            run_dir=self.prepare();started=time.monotonic()
            code=self.runtime(run_dir,post_wait=lambda:time.sleep(1))
            self.assertEqual(code,1)
            self.assertLess(time.monotonic()-started,0.5)
            self.assertTrue((run_dir/'execution-reservation.json').exists())
            summary=json.loads((run_dir/'summary.json').read_text())
            self.assertEqual(summary['failure']['type'],'DriverDeadline')
            self.assertEqual(summary['agent']['model_attempts'],0)
            self.assertFalse(self.clients)

    def test_input_snapshot_and_source_drift_rejected(self):
        for target in ['snapshot','source','initial']:
            run_dir=self.prepare()
            if target=='snapshot':
                run=json.loads((run_dir/'run.json').read_text());path=run_dir/run['input_snapshots'][0]['snapshot']
            elif target=='source':path=self.root/self.core.CODE_PATHS[0]
            else:path=run_dir/'initial-request.json'
            before=path.read_bytes();path.write_bytes(b'changed')
            self.assertEqual(self.runtime(run_dir),1)
            self.assertFalse((run_dir/'execution-reservation.json').exists())
            path.write_bytes(before)

    def test_provisional_location_cannot_be_promoted_in_place(self):
        self.manifest_path=self.write('outputs/data/mmbrowsecomp/cf82a2390aa7-candidates-v0.1/manifest.json',self.manifest)
        with self.assertRaises(ValueError):self.prepare()

    def test_output_symlink_rejected_without_writing_target(self):
        run_dir=self.prepare();outside=self.root/'reviews/symlink-target';outside.mkdir()
        (run_dir/'results').symlink_to(outside,target_is_directory=True)
        self.assertEqual(self.runtime(run_dir),1)
        self.assertFalse(list(outside.iterdir()))

    def test_manifest_review_flags_and_ratios_use_strict_types(self):
        for field,value in [('eligible',1),('video_required',0),('image_item_count',True),
                            ('image_ratio',float('nan')),('image_ratio',0.61),
                            ('independent_external_images_min',True)]:
            manifest=deepcopy(self.manifest);manifest['reviews'][0][field]=value
            self.manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):self.prepare()

    def test_exact_explicit_proxy_hosts_are_validated(self):
        for hosts in [['*.example.com'],['EXAMPLE.COM'],['localhost'],['example.com/path']]:
            with self.assertRaises(ValueError):
                self.driver.prepare(root=self.root,manifest_path=self.manifest_path,
                    task_id='synthetic-dev',config_path=self.config_path,gpu_uuid='GPU-synthetic',
                    minimum_free_mib=100,proxy_dns_hosts=hosts)


    def test_failure_details_are_private_and_stdout_is_sanitized(self):
        run_dir=self.prepare();output=io.StringIO()
        with patch('sys.stdout',output):self.runtime(run_dir,fail_warmup=True)
        self.assertNotIn('sensitive warmup error',output.getvalue())
        summary=json.loads((run_dir/'summary.json').read_text())
        self.assertIn('failure_record',summary)
        evidence=run_dir/summary['failure_record']
        record=json.loads(evidence.read_text())
        self.assertIn('sensitive warmup error',record['message'])
        self.assertIn('Traceback',record['traceback'])
        self.assertEqual(record['stage'],'warmup')
        self.assertEqual(evidence.stat().st_mode&0o077,0)

    def test_cli_prepare_prints_reviewable_launch_metadata(self):
        run_dir=self.prepare();output=io.StringIO()
        with patch.object(self.driver,'prepare',return_value=run_dir),patch('sys.stdout',output):
            code=self.driver.main(['--prepare','--manifest','synthetic.json','--task-id','synthetic-dev',
                '--config','synthetic.config.json','--gpu-uuid','GPU-synthetic','--minimum-free-mib','100'])
        self.assertEqual(code,0)
        try:metadata=json.loads(output.getvalue())
        except ValueError:self.fail('prepare must print structured launch metadata')
        for key in ['run_tag','run_dir','launcher_log','status_file','launch_command']:
            self.assertIn(key,metadata)


    def test_material_local_dependency_drift_is_rejected(self):
        for relative in ['sdbench/metrics.py','sdbench/compare.py','sdbench/runner.py',
                         'sdbench/__init__.py','sdbench/backends/__init__.py','sdbench/swe_tools.py',
                         'sdbench/duckduckgo_search.py']:
            self.write(relative,'synthetic dependency before')
            run_dir=self.prepare()
            self.write(relative,'synthetic dependency changed')
            self.assertEqual(self.runtime(run_dir),1,relative)
            self.assertFalse((run_dir/'execution-reservation.json').exists(),relative)

    def test_changed_fixed_search_providers_rejected_before_reservation(self):
        run_dir=self.prepare();run=json.loads((run_dir/'run.json').read_text())
        run['search_providers']={'search_web':'bing','search_images':'bing'}
        (run_dir/'run.json').write_text(json.dumps(run))
        self.assertEqual(self.runtime(run_dir),1)
        self.assertFalse((run_dir/'execution-reservation.json').exists())
        self.assertFalse(self.clients)

    def test_finalization_failure_has_private_detail_and_preserves_prior_failures(self):
        for options in [{},{'fail_warmup':True},{'close_failure':True}]:
            run_dir=self.prepare();output=io.StringIO()
            with patch.object(self.driver,'trajectory_evidence',side_effect=RuntimeError('private evidence failure')),patch('sys.stdout',output):
                self.assertEqual(self.runtime(run_dir,**options),1)
            summary=json.loads((run_dir/'summary.json').read_text())
            self.assertIn('finalization_failure_record',summary)
            diagnostic=run_dir/summary['finalization_failure_record']
            detail=json.loads(diagnostic.read_text())
            self.assertEqual(detail['stage'],'trajectory_evidence')
            self.assertEqual(detail['message'],'private evidence failure')
            self.assertIn('Traceback',detail['traceback'])
            self.assertEqual(diagnostic.stat().st_mode&0o077,0)
            self.assertNotIn('private evidence failure',output.getvalue())
            if options.get('fail_warmup'):
                self.assertTrue((run_dir/summary['failure_record']).is_file())
            if options.get('close_failure'):
                self.assertTrue((run_dir/summary['cleanup_failure_record']).is_file())

    def test_worker_status_failure_has_private_diagnostic(self):
        run_dir=self.prepare();original=self.driver.write_json
        def write(path,value):
            if str(path).endswith('.worker.status.json'):raise OSError('private worker status failure')
            return original(path,value)
        with patch.object(self.driver,'write_json',side_effect=write):
            self.assertEqual(self.runtime(run_dir),1)
        summary=json.loads((run_dir/'summary.json').read_text())
        self.assertIn('finalization_failure_record',summary)
        detail=json.loads((run_dir/summary['finalization_failure_record']).read_text())
        self.assertEqual(detail['stage'],'worker_status')
        self.assertEqual(detail['message'],'private worker status failure')


    def test_summary_write_failure_links_finalization_diagnostic(self):
        run_dir=self.prepare();original=self.driver.write_json;failed=[]
        def write(path,value):
            if (Path(path).name=='summary.json' or Path(path).name.startswith('summary-publication-')) and not failed:
                failed.append(True);raise OSError('private first summary failure')
            return original(path,value)
        with patch.object(self.driver,'write_json',side_effect=write):
            self.assertEqual(self.runtime(run_dir),1)
        summary=json.loads((run_dir/'summary.json').read_text())
        self.assertIn('finalization_failure_record',summary)
        detail=json.loads((run_dir/summary['finalization_failure_record']).read_text())
        self.assertEqual(detail['stage'],'summary_write')
        self.assertEqual(detail['message'],'private first summary failure')


    def test_partial_or_optimistic_summary_write_recovers_failed_canonical(self):
        for mode in ['partial','optimistic']:
            run_dir=self.prepare();original=self.driver.write_json;failed=[]
            def write(path,value):
                path=Path(path)
                if (path.name=='summary.json' or path.name.startswith('summary-publication-')) and not failed:
                    failed.append(True)
                    if mode=='partial':self.driver.private_write(path,b'{"status":')
                    else:original(path,value)
                    raise OSError('private after-creation publication failure')
                return original(path,value)
            with patch.object(self.driver,'write_json',side_effect=write):
                self.assertEqual(self.runtime(run_dir),1)
            try:summary=json.loads((run_dir/'summary.json').read_text())
            except ValueError:self.fail('canonical summary must remain valid after partial publication')
            self.assertEqual(summary['status'],'failed')
            self.assertEqual(summary['exit_code'],1)
            self.assertIn('finalization_failure_record',summary)
            self.assertIn('summary_publication_evidence',summary)
            self.assertTrue(summary['summary_publication_evidence'])
            diagnostic=json.loads((run_dir/summary['finalization_failure_record']).read_text())
            self.assertEqual(diagnostic['stage'],'summary_write')
            preserved=[run_dir/path for path in summary['summary_publication_evidence']]
            self.assertTrue(all(path.exists() for path in preserved))
            self.assertTrue(all(path.stat().st_mode&0o077==0 for path in preserved))
            if mode=='partial':self.assertTrue(any(path.read_bytes()==b'{"status":' for path in preserved))
            else:self.assertTrue(any(json.loads(path.read_text()).get('status')=='passed' for path in preserved))
            canonical=(run_dir/'summary.json').read_bytes()
            with self.assertRaises(FileExistsError):self.runtime(run_dir)
            self.assertEqual((run_dir/'summary.json').read_bytes(),canonical)

    def test_qwen_package_source_set_is_bound_and_rechecked(self):
        for backend in ['qwen-vispec','qwen-hivis']:
            for change in ['changed','deleted','added']:
                self.fixture(backend)
                package='third_party/ViSpec/vispec' if backend=='qwen-vispec' else 'third_party/HiViS/hivis'
                path=self.root/package/'nested/helpers.py'
                run_dir=self.prepare()
                run=json.loads((run_dir/'run.json').read_text())
                self.assertIn(str(path.relative_to(self.root)),{r['path'] for r in run['input_snapshots']})
                if change=='changed':path.write_text('changed source')
                elif change=='deleted':path.unlink()
                else:self.write(package+'/nested/added.py','added source')
                self.assertEqual(self.runtime(run_dir),1)
                self.assertFalse((run_dir/'execution-reservation.json').exists())
                if change=='added':(self.root/package/'nested/added.py').unlink()

    def test_qwen_missing_required_source_is_rejected_before_preparation(self):
        self.fixture('qwen-vispec')
        (self.root/'third_party/ViSpec/vispec/model/spec_model_ours.py').unlink()
        with self.assertRaises(ValueError):self.prepare()


    def test_post_rename_publication_failure_preserves_attempt_and_publishes_failed(self):
        run_dir=self.prepare();original=self.driver.os.replace;failed=[]
        def replace(source,destination):
            original(source,destination)
            if Path(destination).name=='summary.json' and not failed:
                failed.append(True);raise OSError('private post-rename failure')
        with patch.object(self.driver.os,'replace',side_effect=replace):
            self.assertEqual(self.runtime(run_dir),1)
        summary=json.loads((run_dir/'summary.json').read_text())
        self.assertEqual((summary['status'],summary['exit_code']),('failed',1))
        self.assertTrue(summary['summary_publication_evidence'])
        preserved=[run_dir/path for path in summary['summary_publication_evidence']]
        self.assertTrue(any(json.loads(path.read_text()).get('status')=='passed' for path in preserved))
        self.assertTrue(all(path.stat().st_mode&0o077==0 for path in preserved))
        diagnostic=json.loads((run_dir/summary['finalization_failure_record']).read_text())
        self.assertEqual(diagnostic['message'],'private post-rename failure')


if __name__ == '__main__':unittest.main()
