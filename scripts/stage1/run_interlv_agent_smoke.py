#!/usr/bin/env python3
"""One private, offline InterLV Level2 real-Agent engineering smoke. No scoring access."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import sys
import time
from types import SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdbench.agent import AGENT_CONTEXT_TOKENS, MAX_AGENT_OUTPUT_TOKENS, run_agent
from sdbench.client import StreamWorkerClient
from sdbench.contracts import validate_request
from sdbench.gemma_agent import tool_schemas
from sdbench.interlv_data import KB_SHA256, LEVEL2_SHA256, UPSTREAM_REVISION, validate_image_exclusion_policy
from sdbench.interlv_agent import (ACCEPTANCE_POLICY, TOOL_PROTOCOL, StatefulInterLVTools,
                                  initial_instructions, recovery_evidence)
from scripts.stage1.run_swe_agent_smoke import ACTION_PARSING_POLICY, NATIVE_ACTION_PARSING_POLICY, AssistantTextClient

TOPIC = 'outputs/experiments/smoke/interlv-agent'
ADDITIONAL_AUTHORIZATION_PATH = TOPIC + '/level2-additional-trajectory-authorization.json'
DATASET = 'outputs/data/interlv-search/307187ff12ce-level2-dev-v1'
CONFIG_SOURCE = 'outputs/experiments/smoke/mmbrowsecomp-agent/20261021-104619-mmbrowsecomp-agent-qwen-vispec-ar-8ee2720b/ar.config.json'
CONFIG_SOURCE_SHA256 = 'f648b87623cc77f8a84322284b24056faa319097474a4bf6dc8712733c7e2978'
GEMMA_CONFIG_SOURCE = 'outputs/experiments/smoke/decode-consistency/20261021-151452-gemma-fp32-vision-bf16-decode-matrix-replay/gemma-ar.config.json'
GEMMA_CONFIG_SOURCE_SHA256 = 'e75e29c5a48b8d0f1278886e03d1c4a62e31ce870bccea0875334d6f89ab95e4'
GEMMA_WORKER_PYTHON = 'envs/gemma/bin/python'
DEV_SHA256 = '6116ce612f8550ddad9cd544849546403a97b08b7f0e8b1583bff91a1d4a830e'
ORIGINAL_SHA256 = 'fa14e11e0effc1280a995e3b8bac7df8e71f7564fa99274ca276f5b441f523e2'
GPU_UUID = 'GPU-fdfd67a7-e3ac-c30d-60dc-92a5a5878ea7'
WORKER_PYTHON = 'envs/qwen-vispec/bin/python'
CONTROLLER_PYTHON = 'envs/interlv-retriever/bin/python'
EMBEDDING_MODEL = 'models/Qwen3-VL-Embedding-2B'
INDEX_FILES = ('records.jsonl', 'text_vectors.npy', 'image_vectors.npy')
APPROVED_RESOURCES = (WORKER_PYTHON, CONTROLLER_PYTHON, EMBEDDING_MODEL,
                      'models/Qwen2.5-VL-7B-Instruct', 'models/ViSpec-Qwen2.5-VL-7B-Instruct',
                      GEMMA_WORKER_PYTHON, 'models/gemma-4-12B-it')
INPUT_PATH_KEYS = ('dataset', 'index_dir', 'kb_file', 'image_root', 'asset_manifest')
BUDGET = {'max_agent_trajectories': 1, 'max_turns': 7, 'max_new_tokens': MAX_AGENT_OUTPUT_TOKENS,
          'task_seconds': 1200, 'worker_request_seconds': 120, 'worker_load_seconds': 600, 'gpu_wait_seconds': 60,
          'minimum_free_mib': 65000, 'launcher_seconds': 1800, 'automatic_retries': 0}
CODE_PATHS = ('scripts/stage1/run_interlv_agent_smoke.py', 'scripts/stage1/run_swe_agent_smoke.py',
              'scripts/decode/run_decode_matrix.py', 'scripts/launch_job.sh', 'sdbench/agent.py',
              'sdbench/client.py', 'sdbench/contracts.py', 'sdbench/interlv_data.py',
              'sdbench/interlv_retrieval.py', 'sdbench/stream_worker.py',
              'sdbench/backends/qwen.py', 'sdbench/backends/__init__.py', 'sdbench/runtime.py',
              'sdbench/worker.py', 'sdbench/metrics.py', 'models/manifest.json')
CODE_PATHS += tuple(str(path.relative_to(ROOT)) for path in sorted((ROOT / 'third_party/ViSpec/vispec').rglob('*.py')))
CODE_PATHS += ('third_party/Qwen3-VL-Embedding/src/models/qwen3_vl_embedding.py',)
CODE_PATHS += ('sdbench/interlv_agent.py', 'sdbench/gemma_agent.py',
               'sdbench/backends/gemma.py', 'sdbench/backends/gemma_decode.py',
               'scripts/stage1/run_interlv_timeout_retry.py')


def now():
    return datetime.now().astimezone().isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def local(root, value):
    path = Path(os.path.abspath(Path(root) / value))
    if path.name in ('scoring.jsonl', 'level2.original.json') or path.resolve().name in ('scoring.jsonl', 'level2.original.json'):
        raise ValueError('scoring/original plaintext access is forbidden')
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('input path must remain inside project')
    return path


def approved_resource(root, value):
    """Only these approved environment/model entry points may resolve to shared storage."""
    path = Path(os.path.abspath(Path(root) / value))
    if path not in {Path(root) / relative for relative in APPROVED_RESOURCES}:
        raise ValueError('path is not an approved resource')
    if not path.exists():
        raise ValueError('required approved resource is unavailable')
    return path


def write_private(path, value):
    path = Path(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        stream.write(value if isinstance(value, str) else json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + '\n')


def private_dir(path):
    Path(path).mkdir(mode=0o700, parents=True, exist_ok=True)
    Path(path).chmod(0o700)


def net_namespace():
    return os.readlink('/proc/self/ns/net')


def log_paths(tag, launch):
    prefix = f'outputs/logs/eval/smoke/{tag}.{launch}'
    return {key: prefix + suffix for key, suffix in (
        ('launcher_log', '.launcher.log'), ('wait_log', '.wait.log'),
        ('worker_log', '.worker.log'), ('worker_status', '.worker.status.json'), ('status_file', '.status'))}


def load_development(root, dataset):
    """Read only allowlisted input and public metadata; never open original/scoring."""
    directory = local(root, dataset)
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    expected_split = {'dev_ids': [169], 'holdout_ids': [i for i in range(1, 226) if i != 169]}
    if (manifest.get('schema_version') != 1 or manifest.get('upstream_revision') != UPSTREAM_REVISION
            or manifest.get('counts') != {'level2': 225, 'dev': 1, 'holdout': 224}
            or manifest.get('split') != expected_split
            or manifest.get('inputs', {}).get('kb_sha256') != KB_SHA256
            or manifest.get('inputs', {}).get('level2_encrypted_sha256') != LEVEL2_SHA256
            or manifest.get('outputs', {}).get('level2.original.json', {}).get('sha256') != ORIGINAL_SHA256):
        raise ValueError('development manifest differs from frozen split/source')
    inputs = directory / 'private/dev_inputs.jsonl'
    if sha256(inputs) != DEV_SHA256 or manifest['outputs'].get('dev_inputs.jsonl') != {'sha256': DEV_SHA256}:
        raise ValueError('development input hash differs from frozen selection')
    rows = _jsonl(inputs)
    if (len(rows) != 1 or not isinstance(rows[0], dict) or set(rows[0]) != {'id', 'question'}
            or type(rows[0]['id']) is not int or rows[0]['id'] != 169
            or not isinstance(rows[0]['question'], str) or not rows[0]['question'].strip()):
        raise ValueError('development input schema must contain only selected id/question')
    initial = validate_request({'request_id': 'interlv-level2:dev:initial', 'benchmark': 'interlv-level2',
        'task_id': 'dev', 'turn_id': 0, 'messages': [{'role': 'user', 'content': rows[0]['question']}],
        'generation': {'max_new_tokens': BUDGET['max_new_tokens'], 'temperature': 0.0}})
    return initial, {str(p.relative_to(root)): sha256(p) for p in (manifest_path, inputs)}


def target_profile(gemma_thinking=False, gemma_native_tools=False):
    if type(gemma_thinking) is not bool:
        raise ValueError('gemma_thinking must be boolean')
    if type(gemma_native_tools) is not bool:
        raise ValueError('gemma_native_tools must be boolean')
    if gemma_native_tools and not gemma_thinking:
        raise ValueError('gemma_native_tools requires gemma_thinking')
    if gemma_thinking:
        return GEMMA_CONFIG_SOURCE, GEMMA_CONFIG_SOURCE_SHA256, GEMMA_WORKER_PYTHON
    return CONFIG_SOURCE, CONFIG_SOURCE_SHA256, WORKER_PYTHON


def config_snapshot(root, gemma_thinking=False, gemma_native_tools=False):
    source_path, source_sha256, worker_python = target_profile(gemma_thinking, gemma_native_tools)
    source = local(root, source_path)
    if sha256(source) != source_sha256:
        raise ValueError('approved AR source configuration hash differs')
    config = json.loads(source.read_text())
    if (config.get('backend') != ('gemma' if gemma_thinking else 'qwen-vispec')
            or config.get('method') != 'ar' or config.get('dtype') != 'float32'
            or config.get('max_context_tokens') != 8192):
        raise ValueError('approved AR precision/context differs')
    if gemma_thinking:
        if config.get('vision_dtype') != 'bfloat16':
            raise ValueError('approved Gemma vision precision differs')
        config['enable_thinking'] = True
        if gemma_native_tools:
            config['native_tool_protocol'] = True
        else:
            config.pop('native_tool_protocol', None)
    else:
        config['max_pixels'] = 131072
    # The archived source remains unchanged; new runs freeze their own copy.
    config['max_context_tokens'] = AGENT_CONTEXT_TOKENS
    for path in (worker_python, CONTROLLER_PYTHON, config['target_path'], EMBEDDING_MODEL):
        approved_resource(root, path)
    if 'draft_path' in config:
        approved_resource(root, config['draft_path'])
    return config


def index_snapshot(root, index_dir, kb_file, image_root, asset_manifest):
    directory, kb, images, asset = [local(root, p) for p in (index_dir, kb_file, image_root, asset_manifest)]
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assets = manifest.get('assets', {})
    provenance = json.loads(asset.read_text())
    policy = manifest.get('image_exclusion_policy')
    excluded = validate_image_exclusion_policy(policy, development_id=169) if policy is not None else []
    if (manifest.get('excluded_missing_qids', []) != excluded
            or provenance.get('image_exclusion_policy') != policy
            or (policy is not None and manifest.get('asset_manifest_sha256') != sha256(asset))):
        raise ValueError('index and asset exclusion policies differ')
    expected = {'kb_rows': 14943, 'declared_images': 12373, 'original_blank': 2570,
                'present': 12373 - len(excluded), 'missing': len(excluded), 'corrupt': 0,
                'ready_for_index': not bool(excluded)}
    if excluded:
        expected.update(ready_for_subset_index=True,
                        excluded_missing_images=[{'row_index': 10405, 'qid': 'Q5628230'}])
    if (not images.is_dir() or manifest.get('ready') is not True or manifest.get('row_count') != 14943
            or manifest.get('kb_sha256') != KB_SHA256 or sha256(kb) != KB_SHA256
            or any(assets.get(key) != value for key, value in expected.items())
            or len(assets.get('verified_images', [])) != expected['present']
            or set(manifest.get('files', {})) != set(INDEX_FILES)):
        raise ValueError('retrieval index is incomplete or not the full pinned KB')
    audit = provenance.get('audit', {})
    if (provenance.get('kb_sha256') != KB_SHA256 or provenance.get('official_accuracy_eligible') is not False
            or any(audit.get(key) != value for key, value in expected.items())
            or audit.get('verified_images') != assets.get('verified_images')):
        raise ValueError('asset provenance is incomplete or differs from indexed images')
    paths = [manifest_path, asset, kb]
    for name in INDEX_FILES:
        path = directory / name
        if sha256(path) != manifest['files'][name]:
            raise ValueError('index file hash differs')
        paths.append(path)
    # Asset preparation owns archive verification; bind its explicit prior manifest.
    if 'parent_manifest' in provenance or 'parent_manifest_sha256' in provenance:
        parent = local(root, provenance.get('parent_manifest', ''))
        if not parent.is_file() or sha256(parent) != provenance.get('parent_manifest_sha256'):
            raise ValueError('asset parent manifest hash differs or is unavailable')
        paths.append(parent)
    return {str(path.relative_to(root)): sha256(path) for path in paths}


def additional_authorization_snapshot(root):
    """Bind the one explicitly approved extra attempt to the original failed run."""
    root = Path(root).absolute()
    path = local(root, ADDITIONAL_AUTHORIZATION_PATH)
    authorization = json.loads(path.read_text())
    previous = local(root, TOPIC + '/level2-execution-reservation.json')
    reservation = json.loads(previous.read_text())
    tag = reservation.get('run_tag')
    if not isinstance(tag, str) or not tag or '/' in tag or tag in ('.', '..'):
        raise ValueError('original reservation identity invalid')
    summary_path = local(root, TOPIC + '/' + tag + '/summary.json')
    previous_run_path = local(root, TOPIC + '/' + tag + '/run.json')
    summary = json.loads(summary_path.read_text())
    if (authorization.get('approved') is not True
            or type(authorization.get('additional_trajectories')) is not int
            or authorization['additional_trajectories'] != 1
            or authorization.get('previous_run_tag') != tag
            or authorization.get('previous_reservation_sha256') != sha256(previous)
            or authorization.get('previous_summary_sha256') != sha256(summary_path)
            or authorization.get('previous_run_sha256') != sha256(previous_run_path)
            or summary.get('status') != 'failed'
            or type(summary.get('exit_code')) is not int or summary['exit_code'] == 0):
        raise ValueError('additional trajectory authorization differs from failed original run')
    return {'path': ADDITIONAL_AUTHORIZATION_PATH, 'sha256': sha256(path),
            'previous_run_path': str(previous_run_path.relative_to(root)),
            'previous_run_sha256': sha256(previous_run_path)}


def validate_additional_scope(root, snapshot, current):
    if snapshot is None:
        return
    previous = json.loads(local(root, snapshot['previous_run_path']).read_text())
    fields = (*INPUT_PATH_KEYS, 'initial_sha256', 'config_snapshot', 'input_sha256',
              'budget', 'gpu_uuid', 'worker_python', 'controller_python',
              'tool_protocol', 'acceptance_policy')
    if any(key not in previous or current.get(key) != previous[key] for key in fields):
        raise ValueError('additional trajectory scope differs from authorized original inputs/configuration')


def tool_instructions(additional=False, gemma_thinking=False, gemma_native_tools=False):
    # The extra-attempt flag controls reservation accounting, not tool state.
    instructions = initial_instructions()
    if gemma_native_tools:
        instructions = instructions.replace(
            'Return exactly one JSON action object per turn, with no surrounding prose.',
            'Use the native thinking channel to reason about the next step, then emit exactly one '
            'native function call using the available tool declarations.')
    elif gemma_thinking:
        instructions = instructions.replace(
            'Return exactly one JSON action object per turn, with no surrounding prose.',
            'Use the native thinking channel to reason about the next step. '
            'Your final response, after thinking, must be exactly one JSON action object '
            'with no surrounding prose.')
    return instructions


def prepare(*, dataset, index_dir, kb_file, image_root, asset_manifest=None,
            additional_trajectory=False, gemma_thinking=False, gemma_native_tools=False,
            retry_group=None, root=ROOT):
    root = Path(root).absolute()
    source_path, _, worker_python = target_profile(gemma_thinking, gemma_native_tools)
    if gemma_thinking and additional_trajectory:
        raise ValueError('Gemma thinking cannot reuse the legacy additional trajectory authorization')
    additional = additional_authorization_snapshot(root) if additional_trajectory else None
    previous = os.umask(0o077)
    try:
        initial, inputs = load_development(root, dataset)
        config = config_snapshot(root, gemma_thinking, gemma_native_tools)
        image_root = local(root, image_root)
        asset_manifest = asset_manifest or image_root.parent / 'manifest.json'
        inputs.update(index_snapshot(root, index_dir, kb_file, image_root, asset_manifest))
        inputs[source_path] = sha256(root / source_path)
        validate_additional_scope(root, additional, {
            'dataset': str(local(root, dataset).relative_to(root)),
            'index_dir': str(local(root, index_dir).relative_to(root)),
            'kb_file': str(local(root, kb_file).relative_to(root)),
            'image_root': str(image_root.relative_to(root)),
            'asset_manifest': str(local(root, asset_manifest).relative_to(root)),
            'initial_sha256': hashlib.sha256(json.dumps(initial, sort_keys=True).encode()).hexdigest(),
            'config_snapshot': config, 'input_sha256': inputs, 'budget': BUDGET,
            'gpu_uuid': GPU_UUID, 'worker_python': worker_python,
            'controller_python': CONTROLLER_PYTHON,
            'tool_protocol': TOOL_PROTOCOL, 'acceptance_policy': ACCEPTANCE_POLICY,
        })
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        target_name = 'gemma-native-tools' if gemma_native_tools else ('gemma-thinking' if gemma_thinking else 'qwen')
        tag = f'{stamp}-interlv-agent-{target_name}-ar-{uuid.uuid4().hex[:8]}'
        launch_id = f'{stamp}-{uuid.uuid4().hex[:8]}'
        private_dir(root / TOPIC)
        directory = root / TOPIC / tag
        directory.mkdir(mode=0o700)
        private_dir(root / 'outputs/logs/eval/smoke')
        run = {'run_tag': tag, 'launch_id': launch_id, 'run_type': 'smoke', 'mode': 'real_agent',
            'purpose': 'Validate offline local retrieval, two new-image feedback rounds and subsequent actual model use',
            'created_at': now(), 'budget': deepcopy(BUDGET), 'gpu_uuid': GPU_UUID,
            'additional_authorization': additional, 'gemma_thinking': gemma_thinking,
            'gemma_native_tools': gemma_native_tools,
            'retry_group': deepcopy(retry_group),
            'action_parsing_policy': deepcopy(NATIVE_ACTION_PARSING_POLICY if gemma_native_tools else
                                              ACTION_PARSING_POLICY if gemma_thinking else {'name': 'strict_json_v1'}),
            'tool_instructions': tool_instructions(bool(additional), gemma_thinking, gemma_native_tools),
            'tool_protocol': TOOL_PROTOCOL, 'acceptance_policy': ACCEPTANCE_POLICY,
            'controller_python': CONTROLLER_PYTHON, 'worker_python': worker_python,
            'config_source': source_path, 'config_snapshot': config, 'input_sha256': inputs,
            'code_sha256': {p: sha256(root / p) for p in CODE_PATHS},
            'parent_network_namespace': net_namespace(), 'dataset': str(local(root, dataset).relative_to(root)),
            'index_dir': str(local(root, index_dir).relative_to(root)),
            'kb_file': str(local(root, kb_file).relative_to(root)), 'image_root': str(image_root.relative_to(root)),
            'asset_manifest': str(local(root, asset_manifest).relative_to(root)),
            'quality_evaluated': False, 'official_accuracy_eligible': False,
            'image_exclusion_policy': json.loads((local(root, index_dir) / 'manifest.json').read_text()).get('image_exclusion_policy'),
            'protocol': ('Gemma native function calls/reasoning and structured tool history' if gemma_native_tools else
                         'Project JSON final action/full archived history') + '; top-k 2, text 400 characters; native target image processing',
            'initial_sha256': hashlib.sha256(json.dumps(initial, sort_keys=True).encode()).hexdigest(),
            **log_paths(tag, launch_id)}
        input_paths = {key: {'path': run[key], 'resolved': str(local(root, run[key]).resolve())}
                       for key in INPUT_PATH_KEYS}
        input_paths['resources'] = {relative: str(approved_resource(root, relative).resolve())
            for relative in (worker_python, CONTROLLER_PYTHON, EMBEDDING_MODEL, config['target_path'],
                             *([config['draft_path']] if 'draft_path' in config else []))}
        write_private(directory / 'input-paths.json', input_paths)
        run['input_paths_sha256'] = sha256(directory / 'input-paths.json')
        command = ['timeout', '--foreground', '--signal=TERM', '--kill-after=5s', '1800s', 'unshare', '--user', '--map-root-user', '--net',
                   *(['--pid', '--fork', '--kill-child=KILL', '--mount-proc'] if retry_group is not None else []),
                   'env', 'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1', f'CUDA_VISIBLE_DEVICES={GPU_UUID}',
                   str(root / CONTROLLER_PYTHON), '-B', 'scripts/stage1/run_interlv_agent_smoke.py', '--run', str(directory.relative_to(root))]
        run['command'] = command
        for name, value in (('run.json', run), ('ar.config.json', config), ('initial-request.json', initial)):
            write_private(directory / name, value)
        launch = ['bash', 'scripts/launch_job.sh', tag, run['status_file'], *command]
        write_private(directory / 'launch.sh', '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\numask 077\ncd '
                      + shlex.quote(str(root)) + '\nexec ' + shlex.join(launch) + ' > ' + shlex.quote(run['launcher_log']) + ' 2>&1\n')
        write_private(directory / 'README.md', '# Private InterLV Agent smoke\n\nrun.json binds inputs, configuration, code and budgets. '
                      'initial-request.json is private question-only input. input-paths.json binds input locations and approved shared resource targets. '
                      'launch.sh enters an offline network namespace via launch_job.sh. '
                      'Execution creates results/ with raw worker records and complete requests/events, worker status and summary.json. No quality score.\n')
        return directory
    finally:
        os.umask(previous)


def reserve_execution(root, tag, *, additional_authorization=None, gemma_thinking=False,
                      gemma_native_tools=False, retry_group=None):
    target_profile(gemma_thinking, gemma_native_tools)
    if gemma_thinking and additional_authorization is not None:
        raise ValueError("Gemma thinking cannot reuse legacy additional authorization")
    if retry_group is not None:
        from scripts.stage1.run_interlv_timeout_retry import reserve_attempt
        if not gemma_native_tools or additional_authorization is not None:
            raise ValueError('timeout retries require native Gemma tools')
        return reserve_attempt(root, tag, retry_group)
    directory = Path(root) / TOPIC
    private_dir(directory)
    filename = 'level2-gemma-thinking-execution-reservation.json' if gemma_thinking else 'level2-execution-reservation.json'
    if gemma_native_tools:
        filename = 'level2-gemma-native-tools-execution-reservation.json'
    if additional_authorization is not None:
        if additional_authorization != additional_authorization_snapshot(root):
            raise ValueError('additional authorization changed before reservation')
        filename = 'level2-additional-execution-reservation.json'
    write_private(directory / filename, {'run_tag': tag, 'reserved_at': now(),
        'max_agent_trajectories': 1, 'failure_consumes_reservation': True,
        'additional_authorization': additional_authorization, 'gemma_thinking': gemma_thinking,
        'gemma_native_tools': gemma_native_tools})
    return TOPIC + '/' + filename


def _revalidate(root, directory, run):
    gemma_thinking = run.get('gemma_thinking', False)
    gemma_native_tools = run.get('gemma_native_tools', False)
    source_path, _, worker_python = target_profile(gemma_thinking, gemma_native_tools)
    if (directory != root / TOPIC / run['run_tag'] or directory.resolve() != directory
            or run.get('budget') != BUDGET or run.get('run_type') != 'smoke'
            or run.get('gpu_uuid') != GPU_UUID or run.get('mode') != 'real_agent'
            or run.get('worker_python') != worker_python or run.get('controller_python') != CONTROLLER_PYTHON
            or run.get('config_source') != source_path
            or run.get('tool_protocol') != TOOL_PROTOCOL
            or run.get('acceptance_policy') != ACCEPTANCE_POLICY
            or any(run.get(k) != v for k, v in log_paths(run['run_tag'], run['launch_id']).items())):
        raise ValueError('prepared identity, paths, resources or budget changed')
    additional = run.get('additional_authorization')
    if gemma_thinking and additional is not None:
        raise ValueError('Gemma thinking cannot reuse legacy additional authorization')
    expected_parsing = (NATIVE_ACTION_PARSING_POLICY if gemma_native_tools else
                        ACTION_PARSING_POLICY if gemma_thinking else {'name': 'strict_json_v1'})
    if run.get('action_parsing_policy') != expected_parsing:
        raise ValueError('prepared action parsing policy changed')
    if additional is not None and additional != additional_authorization_snapshot(root):
        raise ValueError('prepared additional authorization changed')
    validate_additional_scope(root, additional, run)
    if run.get('tool_instructions') != tool_instructions(additional is not None, gemma_thinking, gemma_native_tools):
        raise ValueError('prepared tool instructions changed')
    path_snapshot = directory / 'input-paths.json'
    if sha256(path_snapshot) != run.get('input_paths_sha256'):
        raise ValueError('prepared input paths snapshot changed')
    paths = json.loads(path_snapshot.read_text())
    if any(paths.get(key) != {'path': run.get(key), 'resolved': str(local(root, run[key]).resolve())}
           for key in INPUT_PATH_KEYS):
        raise ValueError('prepared input paths changed')
    if any(str(approved_resource(root, relative).resolve()) != resolved
           for relative, resolved in paths['resources'].items()):
        raise ValueError('approved resource targets changed')
    for key in ('wait_log', 'worker_log', 'worker_status'):
        if os.path.lexists(root / run[key]): raise FileExistsError('execution log/status already exists')
    if set(run.get('code_sha256', {})) != set(CODE_PATHS): raise ValueError('prepared code set differs')
    for path, expected in {**run['code_sha256'], **run['input_sha256']}.items():
        if sha256(local(root, path)) != expected: raise ValueError('prepared code/input content changed')
    if run.get('retry_group') is not None:
        from scripts.stage1.run_interlv_timeout_retry import validate_attempt
        validate_attempt(root, run)
    current_index_inputs = index_snapshot(root, run['index_dir'], run['kb_file'], run['image_root'], run['asset_manifest'])
    if run.get('image_exclusion_policy') != json.loads((local(root, run['index_dir']) / 'manifest.json').read_text()).get('image_exclusion_policy'):
        raise ValueError('prepared exclusion policy changed')
    if any(run['input_sha256'].get(path) != digest for path, digest in current_index_inputs.items()):
        raise ValueError('prepared index paths/hashes changed')
    config = config_snapshot(root, gemma_thinking, gemma_native_tools)
    if config != run['config_snapshot'] or json.loads((directory / 'ar.config.json').read_text()) != config:
        raise ValueError('prepared AR configuration changed')
    initial, _ = load_development(root, run['dataset'])
    if (json.loads((directory / 'initial-request.json').read_text()) != initial
            or hashlib.sha256(json.dumps(initial, sort_keys=True).encode()).hexdigest() != run['initial_sha256']):
        raise ValueError('prepared question-only request changed')
    return initial


def validate_index_before_loading(root, run):
    """Decode all images and verify every record/vector with a metadata-only embedder."""
    from sdbench.interlv_retrieval import LocalIndex
    metadata = json.loads((local(root, run['index_dir']) / 'manifest.json').read_text())['embedding']
    return LocalIndex(local(root, run['index_dir']), kb_file=local(root, run['kb_file']),
                      image_root=local(root, run['image_root']),
                      embedder=SimpleNamespace(metadata=deepcopy(metadata)))


def _images(messages):
    return {(block.get('sha256'), block.get('path')) for message in messages
        for block in (message.get('content') if isinstance(message.get('content'), list) else [])
        if isinstance(block, dict) and block.get('type') == 'image'}


def visual_evidence(requests, events):
    """Count actual successful tool attachments and subsequent completed requests."""
    by_id = {r['request_id']: r for r in requests}
    seen, pending, rounds, uses, tools, records = set(), [], 0, 0, 0, []
    for event in events:
        if event.get('kind') == 'tool':
            obs = event.get('observation', {})
            if obs.get('error_type') or obs.get('exit_code', 0) not in (0, None): continue
            tools += 1
            attached = _images([{'content': obs.get('content')}])
            fresh = {(digest, path) for digest, path in attached if digest not in seen and isinstance(digest, str)
                     and isinstance(path, str) and Path(path).is_file() and sha256(path) == digest}
            if fresh:
                seen.update(digest for digest, _ in fresh)
                rounds += 1
                pending.append({'tool_request_id': event['request_id'], 'images': sorted(fresh)})
        elif event.get('kind') == 'model' and event.get('request_id') in by_id:
            present = _images(by_id[event['request_id']]['messages'])
            for item in list(pending):
                if item['tool_request_id'] != event['request_id'] and set(item['images']) <= present:
                    uses += 1
                    records.append({**item, 'model_request_id': event['request_id']})
                    pending.remove(item)
    return {**recovery_evidence(events),
            'new_image_tool_rounds': rounds, 'new_image_followup_model_uses': uses,
            'successful_tool_calls': tools, 'image_model_use_provenance': records}


def acceptance(agent, evidence, *, warmup_ok, worker_exit_code):
    if evidence.get('nonrecoverable_tool_errors', 0) != 0:
        return False
    for kind in ('tool', 'parse'):
        count = agent.get(kind + '_errors')
        observed = evidence.get('observed_' + kind + '_errors', 0)
        recovered = evidence.get('recovered_' + kind + '_errors', 0)
        unresolved = evidence.get('unrecovered_' + kind + '_errors', 0)
        if (any(type(value) is not int or value < 0 for value in (count, observed, recovered, unresolved))
                or count != observed or recovered + unresolved != observed or unresolved != 0):
            return False
    return bool(warmup_ok and worker_exit_code == 0 and agent.get('model_turns', 0) >= 3
        and agent.get('termination') in ('finished', 'turn_limit')
        and evidence.get('successful_tool_calls', 0) >= 2
        and evidence.get('new_image_tool_rounds', 0) >= 2
        and evidence.get('new_image_followup_model_uses', 0) >= 2)


def _jsonl(path):
    if not Path(path).is_file(): return []
    with Path(path).open(encoding='utf-8', newline='\n') as stream:
        return [json.loads(line) for line in stream if line.strip()]


class DriverDeadline(BaseException):
    pass


def _stop(signum, frame):
    raise DriverDeadline('driver interrupted')


def arm_task_deadline(overall_deadline):
    """Bound synchronous tool/model work as well as cooperative Agent turns."""
    remaining = overall_deadline - time.monotonic()
    if remaining <= 0:
        raise DriverDeadline('overall driver budget exhausted before Agent task')
    seconds = min(BUDGET['task_seconds'], remaining)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    return seconds


def run_prepared(run_dir, *, root=ROOT, client_factory=StreamWorkerClient):
    root = Path(root).absolute()
    directory = local(root, run_dir)
    run = json.loads((directory / 'run.json').read_text())
    if directory != root / TOPIC / run['run_tag'] or (directory / 'summary.json').exists():
        raise ValueError('run identity invalid or already attempted')
    previous_umask = os.umask(0o077)
    started = time.monotonic()
    stage = 'network_namespace'
    client = executor = None
    agent, evidence, failure = {}, {}, None
    worker = {'state': 'not_started', 'exit_code': None}
    warmup_ok = False
    exit_code = 1
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM)}
    for sig in handlers: signal.signal(sig, _stop)
    signal.setitimer(signal.ITIMER_REAL, BUDGET['launcher_seconds'] - 10)
    try:
        if net_namespace() == run.get('parent_network_namespace'):
            raise ValueError('execution requires a separate offline network namespace')
        if (os.environ.get('HF_HUB_OFFLINE') != '1' or os.environ.get('TRANSFORMERS_OFFLINE') != '1'
                or os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID):
            raise ValueError('offline environment or explicit GPU binding differs')
        stage = 'revalidate'
        initial = _revalidate(root, directory, run)
        stage = 'execution_reservation'
        reservation_path = reserve_execution(root, run['run_tag'],
            additional_authorization=run.get('additional_authorization'), gemma_thinking=run.get('gemma_thinking', False),
            gemma_native_tools=run.get('gemma_native_tools', False), retry_group=run.get('retry_group'))
        write_private(directory / 'execution-reservation.json', {'reserved_at': now(), 'global_reservation': reservation_path})
        results = directory / 'results'
        results.mkdir(mode=0o700)
        write_private(results / 'README.md', '# Private trajectory\n\nworker.jsonl retains raw response IDs, text, timing and traces; requests.jsonl/events.jsonl retain full private conversation and actual tool observations.\n')
        stage = 'retrieval_preflight'
        index = validate_index_before_loading(root, run)
        stage = 'gpu_wait'
        from scripts.decode.run_decode_matrix import wait_gpu
        with (root / run['wait_log']).open('x') as log:
            worker['gpu_free_mib_before_loading'] = wait_gpu(GPU_UUID, BUDGET['minimum_free_mib'], BUDGET['gpu_wait_seconds'], log)
        stage = 'retrieval_load'
        from sdbench.interlv_retrieval import QwenEmbedder, ToolExecutor
        retrieval_started = time.monotonic()
        embedder = QwenEmbedder(root / EMBEDDING_MODEL, device='cuda:0')
        if embedder.metadata != index.embedder.metadata:
            raise ValueError('query embedder metadata differs from prevalidated index')
        index.embedder = embedder
        executor = StatefulInterLVTools(ToolExecutor(index, max_calls=7))
        worker['retrieval_load_seconds'] = time.monotonic() - retrieval_started
        stage = 'start_worker'
        client = client_factory(python=run['worker_python'], config=directory / 'ar.config.json', gpu_uuid=GPU_UUID,
            log_path=run['worker_log'], output_path=results / 'worker.jsonl', cwd=root,
            request_timeout=BUDGET['worker_load_seconds'], shutdown_timeout=3)
        client.__enter__()
        worker.update(state='started', started_at=now(), worker_session=client.worker_session)
        native_tools = run.get('gemma_native_tools', False)
        schema_provider = (lambda: tool_schemas(executor.tool_state()['allowed_actions'])) if native_tools else None
        warmup = validate_request({'request_id': f'interlv-warmup:{run["run_tag"]}', 'benchmark': 'interlv-warmup',
            'task_id': 'load-only', 'turn_id': 0, 'messages': [{'role': 'user', 'content': 'Initialize local model.'}],
            'generation': {'max_new_tokens': 0, 'temperature': 0.0},
            **({'tools': schema_provider()} if schema_provider else {})})
        stage = 'warmup'
        write_private(directory / 'warmup-request.json', warmup)
        client.send(warmup)
        warmup_ok = True
        client.request_timeout = BUDGET['worker_request_seconds']
        stage = 'tokenizer'
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(root / run['config_snapshot']['target_path']), local_files_only=True, trust_remote_code=False)
        stage = 'agent'
        worker['task_hard_limit_seconds'] = arm_task_deadline(started + BUDGET['launcher_seconds'] - 10)
        agent = run_agent(AssistantTextClient(client, tokenizer), initial, executor, run['tool_instructions'],
                          directory=results, max_turns=7, max_seconds=1200,
                          allow_thinking=run.get('gemma_thinking', False),
                          allow_native_tools=run.get('gemma_thinking', False),
                          native_tool_protocol=native_tools, tool_schema_provider=schema_provider)
    except BaseException as error:
        # Metadata only: exceptions from model/tools may contain private questions.
        failure = {'stage': stage, 'type': type(error).__name__}
        exit_code = 124 if isinstance(error, DriverDeadline) else 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        pending = []
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT): signal.signal(sig, lambda signum, frame: pending.append(signum))
        try:
            if client is not None:
                try:
                    worker['exit_code'] = client.close(graceful=failure is None)
                    worker['state'] = 'exited'
                except BaseException as error:
                    worker.update(exit_code=client.returncode, cleanup_error=type(error).__name__)
                    failure = failure or {'stage': 'worker_cleanup', 'type': type(error).__name__}
            worker['finished_at'] = now()
            if pending:
                worker['pending_stop_signal'] = pending[0]
            private_dir((root / run['worker_status']).parent)
            write_private(root / run['worker_status'], worker)
            try:
                evidence = visual_evidence(_jsonl(directory / 'results/requests.jsonl'), _jsonl(directory / 'results/events.jsonl'))
            except BaseException as error:
                failure = failure or {'stage': 'visual_evidence', 'type': type(error).__name__}
            passed = failure is None and not pending and acceptance(agent, evidence, warmup_ok=warmup_ok, worker_exit_code=worker['exit_code'])
            if passed: exit_code = 0
            excluded = agent.get('termination') == 'asset_dependency_excluded'
            summary = {'run_tag': run['run_tag'], 'run_type': 'smoke',
                'acceptance_policy': ACCEPTANCE_POLICY, 'tool_protocol': run.get('tool_protocol'),
                'status': 'passed' if passed else ('excluded_missing_image_dependency' if excluded else 'failed'),
                'exit_code': exit_code, 'warmup_ok': warmup_ok, 'worker': worker, 'agent': agent,
                'evidence': evidence, 'tool_stats': executor.stats if executor else {}, 'failure': failure,
                'driver_wall_seconds': time.monotonic() - started, 'finished_at': now(),
                'interrupted': bool(pending),
                'network_namespace': net_namespace(), 'parent_network_namespace': run.get('parent_network_namespace'),
                'quality_evaluated': False, 'official_accuracy_eligible': False,
                'image_exclusion_policy': run.get('image_exclusion_policy'),
                'timing_scope': 'Engineering smoke only; task after zero-token warmup, tool/model timing separated',
                'raw_results': 'results/', 'logs': {k: run[k] for k in ('wait_log', 'worker_log', 'worker_status', 'status_file')}}
            write_private(directory / 'summary.json', summary)
        finally:
            for sig, handler in handlers.items(): signal.signal(sig, handler)
            os.umask(previous_umask)
    print(json.dumps({'run_tag': run['run_tag'], 'status': summary['status'], 'exit_code': exit_code}), flush=True)
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run', type=Path)
    parser.add_argument('--dataset', default=DATASET)
    parser.add_argument('--gemma-thinking', action='store_true',
                        help='Use the pinned Gemma AR target with native thinking for one separate smoke trajectory')
    parser.add_argument('--gemma-native-tools', action='store_true',
                        help='Prepare native-tool retry group: 120s requests, at most 3 retries; implies --gemma-thinking')
    parser.add_argument('--additional-trajectory', action='store_true',
                        help='Prepare the single explicitly authorized additional attempt; original reservation remains')
    for name in ('index-dir', 'kb-file', 'image-root', 'asset-manifest'):
        parser.add_argument('--' + name)
    args = parser.parse_args(argv)
    if args.gemma_native_tools:
        args.gemma_thinking = True
    try:
        if args.prepare:
            if not all((args.index_dir, args.kb_file, args.image_root)):
                parser.error('--prepare requires --index-dir --kb-file --image-root')
            prepare_entry = prepare
            if args.gemma_native_tools:
                from scripts.stage1.run_interlv_timeout_retry import prepare as prepare_entry
            directory = prepare_entry(dataset=args.dataset, index_dir=args.index_dir, kb_file=args.kb_file,
                                image_root=args.image_root, asset_manifest=args.asset_manifest,
                                additional_trajectory=args.additional_trajectory, gemma_thinking=args.gemma_thinking,
                                gemma_native_tools=args.gemma_native_tools)
            print(json.dumps({'run_dir': str(directory.relative_to(ROOT)), 'launch': 'bash ' + str((directory / 'launch.sh').relative_to(ROOT))}))
            return 0
        if args.additional_trajectory or args.gemma_thinking or args.gemma_native_tools:
            parser.error('--additional-trajectory/--gemma-thinking/--gemma-native-tools are only valid with --prepare')
        return run_prepared(args.run)
    except Exception as error:
        print(json.dumps({'status': 'failed', 'error_type': type(error).__name__}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
