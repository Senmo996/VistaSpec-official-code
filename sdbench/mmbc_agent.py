"""Private MM-BrowseComp Agent input validation and image observation accounting.

Frozen manifest contract (trusted manual assertions, not semantic proof):
  schema_version=1, status='frozen', rule_version='v0.2'; protocol_path=PROTOCOL
  and protocol_sha256; dataset_path=DATASET, dataset_sha256=DATASET_SHA256,
  dataset_revision=REVISION. dev_task_ids is nonempty; formal_task_ids may be
  empty. Both contain unique nonempty string IDs and are disjoint. reviews has
  exactly one record per dev ID: split='dev', eligible=true,
  external_image_required=true, text_only_insufficient=true,
  independent_external_images_min>=1,
  video_required=false, image_item_count>=2, checklist_count>=image_item_count,
  finite image_ratio=image_item_count/checklist_count>=0.6,
  mapping_status='verified', source_availability='available', timezone-aware ISO
  source_checked_at. review_evidence and source_evidence each contain project-
  local path and matching sha256. All booleans/integers have strict JSON types.
  Manifest must be distinct from provisional candidate files. Every referenced
  ID must exist uniquely in the pinned raw dataset; only selected dev question
  and original attachments are passed to build_mmbrowsecomp_request. Reviews,
  source metadata, answers and checklists never become model instructions.

Snapshots are private controller artifacts. Payload hash distinction is not
proof of independent image semantics; near-duplicate independence is unreviewed.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re

from .benchmarks import build_mmbrowsecomp_request, select_tasks
from .contracts import validate_request
from .duckduckgo_search import DuckDuckGoSearchTools
from .web_tools import _proxy_dns_hosts, validate_url

PROTOCOL = Path('docs/research/multimodal-agent-benchmark-plan.md')
DATASET = Path('third_party/MM-BrowseComp/data/MMBrowseComp_400.jsonl')
REVISION = 'cf82a2390aa7a7ed3d96f72969d22548eff3e101'
DATASET_SHA256 = 'f4064ed805817a299a3340ae824ae0a830f543dcbad4896fdb088cde843fc14c'
TOPIC = Path('outputs/experiments/smoke/mmbrowsecomp-agent')
ENVS = {name: f'envs/{name}/bin/python' for name in ('gemma','qwen-vispec','qwen-hivis')}
BUDGET = {'max_agent_trajectories':6, 'total_seconds':600, 'driver_seconds':570, 'gpu_wait_seconds':60,
          'task_seconds':300, 'max_turns':8, 'max_new_tokens':512,
          'worker_shutdown_seconds':3, 'max_tool_calls':8, 'tool_seconds':30,
          'max_bytes_per_call':3145728, 'max_total_bytes':25165824,
          'max_redirects':3, 'retries':0, 'paid_api_calls':0,
          'max_view_image_attempts':2, 'max_context_images':4,
          'max_initial_images':2, 'max_image_pixels':2100000}
SEARCH_PROVIDERS = {'search_web':'duckduckgo-lite','search_images':'bing'}
CODE_PATHS = ('scripts/stage1/run_mmbrowsecomp_agent_smoke.py', 'sdbench/mmbc_agent.py',
    'scripts/stage1/run_swe_agent_smoke.py', 'scripts/decode/run_decode_matrix.py', 'scripts/launch_job.sh',
    'sdbench/agent.py', 'sdbench/client.py', 'sdbench/contracts.py', 'sdbench/benchmarks.py',
    'sdbench/web_tools.py', 'sdbench/web_fetch.py', 'sdbench/search_tools.py',
    'sdbench/duckduckgo_search.py',
    'sdbench/stream_worker.py', 'sdbench/worker.py', 'sdbench/runtime.py',
    'sdbench/metrics.py', 'sdbench/compare.py', 'sdbench/runner.py', 'sdbench/swe_tools.py',
    'sdbench/__init__.py', 'sdbench/backends/__init__.py',
    'sdbench/backends/gemma.py', 'sdbench/backends/gemma_decode.py', 'sdbench/backends/qwen.py')
TOOL_INSTRUCTIONS = '''Answer the user's question using the available observations as needed.
Your entire response must be one JSON object. Set "action" to exactly one of the
action strings below and include exactly the keys listed for that action.
These are parameter descriptions, not values to copy:
- "search_web": "action" (string), "query" (string, web search terms).
- "search_images": "action" (string), "query" (string, image search terms).
- "visit_page": "action" (string), "url" (string, public webpage or PDF URL).
- "view_image": "action" (string), "url" (string, public image URL).
- "view_pdf_page": "action" (string), "url" (string, public PDF URL), "page" (integer, 1-based page number).
- "finish": "action" (string), "answer" (string, your completed answer).
Use valid JSON string escaping for quotes, backslashes, and control characters.
For URL actions, use actual public HTTP(S) URLs obtained from the user's question
or prior observed tool results. Do not invent URLs. When an external source URL
is unknown, use search_web or search_images to find it. Original attached images
are already visible and need no tool download.
Search results contain candidate links, not image observations. view_image returns
an actual downloaded image when successful. visit_page also returns a bounded,
page-indexed PDF text excerpt. To observe a PDF visually, use view_pdf_page with
its URL and an integer page starting at 1; it returns that full page as an image.
PDF page views share the image view attempt and context image budgets.
Choose actions using the question and
previous observations. Keep the complete interaction history. Finish when ready.
At most 8 model turns, 512 generated tokens per turn, 8 total tool calls, 2 image
view attempts, 30 seconds per tool, and 300 seconds for this task are available.
Do not use markdown fences, explanations outside the JSON, or extra fields.'''


def now():
    return datetime.now().astimezone().isoformat()


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576), b''): digest.update(block)
    return digest.hexdigest()


def local(root, value, *, exists=True):
    """Real project-local path; reject traversal/symlink redirection of evidence."""
    root=Path(root).absolute()
    path=Path(os.path.abspath(root / Path(value)))
    if path == root or root not in path.parents or path.resolve() != path:
        raise ValueError('path must stay within the real project directory')
    if exists and not path.is_file(): raise ValueError('required local file is unavailable')
    return path


def private_write(path, content):
    with os.fdopen(os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600),'wb') as stream:
        stream.write(content.encode() if isinstance(content,str) else content)


def write_json(path, value):
    private_write(path,json.dumps(value,ensure_ascii=True,allow_nan=False,indent=2)+'\n')


@contextmanager
def private_scope():
    previous=os.umask(0o077)
    try: yield
    finally: os.umask(previous)


def resources(gpu_uuid, minimum_free_mib, proxy_dns_hosts):
    if (not isinstance(gpu_uuid,str) or not re.fullmatch(r'(?:GPU|MIG)-[A-Za-z0-9-]+',gpu_uuid)):
        raise ValueError('explicit single GPU UUID is required')
    if type(minimum_free_mib) is not int or minimum_free_mib <= 0:
        raise ValueError('minimum_free_mib must be a positive integer')
    return list(_proxy_dns_hosts(proxy_dns_hosts))


def image_info(path):
    from PIL import Image
    with Image.open(path) as image:
        width,height=image.size
        if image.format not in ('PNG','JPEG','WEBP','GIF','BMP','TIFF'):
            raise ValueError('unsupported image format')
        if width*height > BUDGET['max_image_pixels']:
            raise ValueError('image resolution exceeds authorized limit')
        image.verify()
    return {'path':str(path),'sha256':sha256(path),'bytes':Path(path).stat().st_size,
            'width':width,'height':height}


def _ids(value, *, empty=False):
    if (not isinstance(value,list) or (not value and not empty)
            or any(not isinstance(x,str) or not x.strip() or x!=x.strip() for x in value)
            or len(value)!=len(set(value))):
        raise ValueError('task IDs must be unique nonempty strings')
    return value


def validate_frozen(root, manifest_path, task_id):
    """Validate all claims before any resource lookup; decrypt selected row only."""
    root=Path(root).absolute(); manifest_path=local(root,manifest_path)
    m=json.loads(manifest_path.read_text())
    if type(m.get('schema_version')) is not int or m['schema_version']!=1 or m.get('status')!='frozen':
        raise ValueError('a schema v1 frozen development manifest is required')
    if m.get('rule_version')!='v0.2': raise ValueError('only approved rule v0.2 is accepted')
    if m.get('protocol_path')!=str(PROTOCOL) or m.get('dataset_path')!=str(DATASET) \
            or m.get('dataset_revision')!=REVISION:
        raise ValueError('frozen manifest source contract differs')
    if (manifest_path==local(root,DATASET)
            or any('candidates-v' in part for part in manifest_path.parts)):
        raise ValueError('frozen manifest must be distinct from provisional data')
    inputs={str(manifest_path.relative_to(root)):sha256(manifest_path)}
    for name, expected in [(PROTOCOL,m.get('protocol_sha256')),(DATASET,m.get('dataset_sha256'))]:
        path=local(root,name); actual=sha256(path)
        if actual!=expected or (name==DATASET and actual!=DATASET_SHA256):
            raise ValueError('frozen input SHA-256 differs')
        inputs[str(name)]=actual
    dev=_ids(m.get('dev_task_ids')); formal=_ids(m.get('formal_task_ids'),empty=True)
    if set(dev)&set(formal) or task_id not in dev:
        raise ValueError('selected task must be dev and split IDs must be disjoint')
    reviews=m.get('reviews')
    if not isinstance(reviews,list): raise ValueError('frozen manual reviews are required')
    indexed={}
    for review in reviews:
        if not isinstance(review,dict): raise ValueError('invalid manual review')
        rid=review.get('task_id')
        if not isinstance(rid,str) or rid in indexed: raise ValueError('duplicate or invalid review ID')
        indexed[rid]=review
        for field,value in [('split','dev'),('eligible',True),('external_image_required',True),
                ('text_only_insufficient',True),
                ('video_required',False),('mapping_status','verified'),('source_availability','available')]:
            if type(review.get(field)) is not type(value) or review[field]!=value:
                raise ValueError('manual review eligibility is incomplete')
        for field,minimum in [('independent_external_images_min',1),
                              ('image_item_count',2),('checklist_count',2)]:
            if type(review.get(field)) is not int or review[field]<minimum:
                raise ValueError('manual review counts do not satisfy v0.2')
        count,total=review['image_item_count'],review['checklist_count']; ratio=review.get('image_ratio')
        if (count>total or type(ratio) not in (int,float) or not math.isfinite(ratio)
                or ratio<0.6 or not math.isclose(ratio,count/total,rel_tol=1e-12,abs_tol=1e-12)):
            raise ValueError('manual review image ratio is invalid')
        try:
            stamp=datetime.fromisoformat(review['source_checked_at'])
            if stamp.utcoffset() is None: raise ValueError()
        except (KeyError,ValueError,TypeError):
            raise ValueError('source_checked_at must have a timezone') from None
        for field in ['review_evidence','source_evidence']:
            ref=review.get(field)
            if not isinstance(ref,dict) or set(ref)!={'path','sha256'}:
                raise ValueError('manual evidence needs a local path and SHA-256')
            path=local(root,ref['path']); digest=sha256(path)
            if digest!=ref['sha256']: raise ValueError('manual review evidence SHA-256 differs')
            inputs[str(path.relative_to(root))]=digest
    if set(indexed)!=set(dev): raise ValueError('reviews must cover exactly the development IDs')
    try:
        rows=[json.loads(line) for line in local(root,DATASET).read_text().splitlines() if line.strip()]
        selected=select_tasks(rows,dev+formal,id_field='id')
        row=next(r for r in selected if str(r['id'])==task_id)
        initial=build_mmbrowsecomp_request(row,repository_root=root/'third_party/MM-BrowseComp',
                                          max_new_tokens=BUDGET['max_new_tokens'])
    except Exception:
        raise ValueError('selected dataset rows or initial content are invalid') from None
    initial['benchmark']='mmbrowsecomp-dev'; initial['request_id']=f'mmbrowsecomp-dev:{task_id}:0'
    images=[block for block in initial['messages'][0]['content'] if block['type']=='image']
    if len(images)>BUDGET['max_initial_images']: raise ValueError('too many original images')
    info=[]
    for block in images:
        path=local(root,block['path']); evidence=image_info(path); info.append(evidence)
        inputs[str(path.relative_to(root))]=evidence['sha256']
    return validate_request(initial),inputs,info



def _qwen_sources(root,backend):
    """Bind the full selected Python package, including AR model/cache wrappers."""
    if backend=='gemma':return {}
    package='third_party/ViSpec/vispec' if backend=='qwen-vispec' else 'third_party/HiViS/hivis'
    entry='spec_model_ours.py' if backend=='qwen-vispec' else 'model_hivis.py'
    utils='utils.py' if backend=='qwen-vispec' else 'utils_hivis.py'
    source=local(root,package,exists=False)
    if not source.is_dir():raise ValueError('required Qwen source package is unavailable')
    required={'__init__.py','model/__init__.py','model/'+entry,'model/'+utils,'model/kv_cache.py'}
    inputs={}
    for directory,directories,files in os.walk(source,followlinks=False):
        directories[:]=sorted(name for name in directories if name!='__pycache__')
        for name in directories:local(root,Path(directory)/name,exists=False)
        for name in sorted(files):
            if name.endswith('.py'):
                path=local(root,Path(directory)/name)
                inputs[str(path.relative_to(root))]=sha256(path)
    if not {str(Path(package)/name) for name in required}<=set(inputs):
        raise ValueError('required Qwen model/cache sources are missing')
    return inputs

def validate_config(root, config_path):
    root=Path(root).absolute();path=local(root,config_path)
    matrix=root/'outputs/experiments/smoke/decode-consistency'
    if path.parent.parent!=matrix or not path.name.endswith('.config.json'):
        raise ValueError('config must be explicitly archived in decode-consistency smoke')
    config=json.loads(path.read_text()); backend=config.get('backend')
    if backend not in ENVS or config.get('method')!='ar': raise ValueError('only supported AR configs are accepted')
    expected_name={'gemma':'gemma-ar','qwen-vispec':'qwen-ar-vispec','qwen-hivis':'qwen-ar-hivis'}[backend]
    if path.name!=expected_name+'.config.json': raise ValueError('explicit custom AR config is required')
    allowed_dtypes=('float16','float32') if backend=='gemma' else ('float32',)
    if (config.get('dtype') not in allowed_dtypes
            or (backend=='gemma' and config.get('vision_dtype')!='bfloat16')):
        raise ValueError('configuration must use the currently validated precision')
    run_path=local(root,path.parent/'run.json'); summary_path=local(root,path.parent/'summary.json')
    archive=json.loads(run_path.read_text()); summary=json.loads(summary_path.read_text())
    if archive.get('run_type')!='smoke' or summary.get('status')!='passed' or summary.get('exit_code')!=0:
        raise ValueError('AR config needs a passed decode-consistency smoke')
    name=path.name[:-len('.config.json')]
    workers=[w for w in archive.get('workers',[]) if w.get('name')==name]
    records=[w for w in summary.get('workers',[]) if w.get('name')==name]
    if len(workers)!=1 or len(records)!=1: raise ValueError('archived AR worker is missing or duplicate')
    worker,record=workers[0],records[0]
    if worker.get('config')!=config or worker.get('python')!=ENVS[backend] or record.get('exit_code')!=0:
        raise ValueError('archived worker config or environment differs')
    status=local(root,worker['status']); output=local(root,record['output'])
    if record.get('status_file')!=worker['status'] or output!=path.parent/'results'/f'{name}.jsonl' or not output.stat().st_size:
        raise ValueError('archived worker evidence differs or is empty')
    status_data=json.loads(status.read_text())
    if status_data.get('exit_code')!=0: raise ValueError('archived worker did not exit successfully')
    # Preserve venv executable symlinks; the worker environment path is significant.
    for env in (ENVS[backend],ENVS['gemma']):
        if not (root/env).is_file(): raise ValueError('required local interpreter is unavailable')
    target=Path(os.path.abspath(root/config['target_path']))
    if root not in target.parents or not target.is_dir(): raise ValueError('local target model is unavailable')
    inputs={str(p.relative_to(root)):sha256(p) for p in (path,run_path,summary_path,status,output)}
    inputs.update(_qwen_sources(root,backend))
    return {**config,'max_context_tokens':8192}, ENVS[backend],inputs


def reserve_execution(root, run_dir):
    """Conservatively consume a combined SWE/MMBC development trajectory."""
    topic=local(root,TOPIC,exists=False); reservation=run_dir/'execution-reservation.json'
    fd=os.open(topic/'execution-budget.lock',os.O_RDWR|os.O_CREAT,0o600)
    with os.fdopen(fd,'r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if reservation.exists(): raise FileExistsError('execution already reserved; no automatic restart')
        swe=list((Path(root)/'outputs/experiments/smoke/swe-agent').glob('*/run.json'))
        mmb=list(topic.glob('*/execution-reservation.json'))
        maximum=BUDGET['max_agent_trajectories']
        if len(swe)+len(mmb)>=maximum:
            raise ValueError(f'combined {maximum}-trajectory development budget exhausted')
        write_json(reservation,{'reserved_at':now(),'swe_runs':len(swe),'prior_mmbc_reservations':len(mmb),
                                'maximum':maximum,'automatic_restart':False})


class ImageLimitError(ValueError):
    pass


class ToolExecutor:
    """Actions share one downloader and archive actual image evidence."""
    def __init__(self,web,initial_images):
        self.web=web;self.search=DuckDuckGoSearchTools(web,max_results=5)
        self.initial={i['sha256'] for i in initial_images};self.context_images=len(initial_images)
        self.view_attempts=0;self.downloads=[];self.calls=0

    def __call__(self,action,remaining):
        name=action.get('action')
        fields={'search_web':{'query'},'search_images':{'query'},'visit_page':{'url'},
                'view_image':{'url'},'view_pdf_page':{'url','page'}}
        if name not in fields or set(action)!={'action'}|fields[name]:
            raise ValueError('tool requires a supported action and its exact arguments')
        if name=='view_pdf_page' and (type(action['page']) is not int or not 1<=action['page']<=1000):
            raise ValueError('PDF page must be an integer in [1, 1000]')
        if self.calls>=BUDGET['max_tool_calls']: raise ValueError('tool call budget exhausted')
        if name in ('view_image','view_pdf_page'):
            self.view_attempts+=1
            if self.view_attempts>BUDGET['max_view_image_attempts']: raise ImageLimitError('image attempt limit reached')
        self.calls+=1
        result=deepcopy((self.search if name.startswith('search_') else self.web)(
            action,min(remaining,BUDGET['tool_seconds'])))
        if name not in ('view_image','view_pdf_page') or result.get('exit_code')!=0 or result.get('error_type'): return result
        try:
            pdf=name=='view_pdf_page'
            path=local(self.web.directory,result['rendered_path'] if pdf else result['decoded_path'])
            image_hash=result.get('rendered_sha256') if pdf else result.get('decoded_sha256')
            image_bytes=result.get('rendered_bytes') if pdf else result.get('decoded_bytes')
            blocks=result['content']
            if (not isinstance(blocks,list) or len([b for b in blocks if b.get('type')=='image'])!=1
                    or next(b['path'] for b in blocks if b.get('type')=='image')!=str(path)
                    or sha256(path)!=image_hash
                    or sha256(path)!=result.get('image_sha256')
                    or path.stat().st_size!=image_bytes):
                raise ValueError('downloaded image content differs from archived payload')
            provenance={}
            if pdf:
                source=local(self.web.directory,result['decoded_path'])
                archive=json.loads(local(self.web.directory,result['metadata_path']).read_text())
                keys=('initial_url','final_url','decoded_path','decoded_bytes','decoded_sha256',
                      'source_pdf_sha256','rendered_path','rendered_bytes','rendered_sha256',
                      'image_path','image_sha256','page','page_count','render_scale_to','content_type')
                with source.open('rb') as stream: magic=stream.read(5)
                if (any(archive.get(key)!=result.get(key) for key in keys)
                        or result.get('image_path')!=str(path)
                        or result.get('initial_url')!=validate_url(action['url'])
                        or result.get('page')!=action['page']
                        or type(result.get('page_count')) is not int
                        or not action['page']<=result['page_count']<=1000
                        or result.get('render_scale_to')!=1400
                        or result.get('content_type','').split(';',1)[0].strip().lower()!='application/pdf'
                        or magic!=b'%PDF-'
                        or sha256(source)!=result.get('decoded_sha256')
                        or sha256(source)!=result.get('source_pdf_sha256')
                        or source.stat().st_size!=result.get('decoded_bytes')):
                    raise ValueError('PDF render differs from archived source or page provenance')
                provenance={'source_url':result['final_url'],'source_pdf_path':str(source),
                    'source_pdf_sha256':result['source_pdf_sha256'],'page':result['page'],
                    'page_count':result['page_count'],'render_scale_to':result['render_scale_to']}
            # Resolution is checked before Pillow decodes and before any model block.
            from PIL import Image
            with Image.open(path) as image:
                width,height=image.size
            entry={'path':str(path),'sha256':sha256(path),'width':width,'height':height,
                   'is_new_payload':sha256(path) not in self.initial,'accepted':False,**provenance}
            self.downloads.append(entry)
            if width*height>BUDGET['max_image_pixels'] or self.context_images>=BUDGET['max_context_images']:
                raise ImageLimitError('image resolution or context image count limit reached')
            image_info(path)
            self.context_images+=1;entry['accepted']=True
            result['verified_image']=entry
        except Exception as error:
            result.update(exit_code=1,error_type=type(error).__name__,
                          content='Image observation rejected; archived download evidence retained.')
        return result


def jsonl(path):
    records=[]
    if not path.exists(): return records
    with path.open() as stream:
        for line in stream:
            try: records.append(json.loads(line))
            except ValueError: break
    return records


def trajectory_evidence(results,executor):
    requests=jsonl(results/'requests.jsonl');events=jsonl(results/'events.jsonl')
    successful={e['request_id'] for e in events if e.get('kind')=='model'}
    accepted={d['path']:d for d in executor.downloads if d['accepted'] and d['is_new_payload']} if executor else {}
    followups=[];delivered=set()
    for request in requests:
        if request['request_id'] not in successful: continue
        seen=set()
        for message in request['messages']:
            if message['role']!='tool' or not isinstance(message['content'],list): continue
            for block in message['content']:
                if block.get('type')=='image' and block.get('path') in accepted:
                    path=Path(block['path'])
                    if sha256(path)==accepted[str(path)]['sha256']: seen.add(str(path))
        if seen:
            followups.append(request['request_id']);delivered.update(accepted[p]['sha256'] for p in seen)
    partial={'model_attempts':len(requests),'model_turns':len(successful),
             'tool_calls':sum(e.get('kind')=='tool' for e in events),
             'parse_errors':sum(e.get('kind')=='parse_error' for e in events),
             'tool_errors':sum(bool(e['observation'].get('error_type') or
                 e['observation'].get('exit_code',0) not in (0,None)) for e in events if e.get('kind')=='tool'),
             'termination':'interrupted_or_failed','partial_counts':True}
    return partial,{'downloaded_images':len(executor.downloads) if executor else 0,
        'unique_new_payload_images':len({d['sha256'] for d in executor.downloads if d['is_new_payload']}) if executor else 0,
        'accepted_new_payload_images':len({d['sha256'] for d in accepted.values()}),
        'delivered_new_payload_images':len(delivered),
        'image_followup_turns':len(followups),'image_followup_request_ids':followups,
        'near_duplicate_independence':'not_reviewed',
        'downloaded_image_evidence':executor.downloads if executor else []}
