#!/usr/bin/env python3
"""Compare official Gemma sampling defaults on frozen development observations.

This standalone diagnostic never changes the production greedy-only contracts.
Its bounded controller temporarily holds the previous diagnostic's CPU controller
so the existing GPU reservation remains effective until this replacement exits.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timedelta
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
SELF = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
from scripts.reproduction import reproduce_balrog as base


def read(path):
    return json.loads(Path(path).read_text())


def identity(pid):
    argv = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    # Read after the last ')' because the process name can contain spaces.
    start = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    return {'pid': pid, 'argv': [v.decode() for v in argv if v], 'start_ticks': start}


def signal_owned(saved, signum, *, process_group=False):
    try:
        if identity(saved['pid']) != saved:
            raise ValueError('Process identity changed; refusing to signal')
        if process_group:
            if os.getpgid(saved['pid']) != saved['pid']:
                raise ValueError('Worker does not own its process group')
            os.killpg(saved['pid'], signum)
        else:
            os.kill(saved['pid'], signum)
        return True
    except (FileNotFoundError, ProcessLookupError):
        return False


def prepare(source, controller_pid):
    old = read(source / 'run.json')
    controller, worker = None, None
    if controller_pid is not None:
        if Path(old['logs']['status']).exists():
            raise ValueError('Old diagnostic already ended; use a fresh formal GPU reservation')
        controller = identity(controller_pid)
        if str(source) not in controller['argv'] or 'execute' not in controller['argv'] or not any(v.endswith('/check_balrog_native_generation.py') for v in controller['argv']):
            raise ValueError('Controller does not own the source diagnostic')
        process = read(source / 'worker-process.json')
        worker = identity(process['pid'])
        if worker['argv'] != process['command'] or 'worker' not in worker['argv']:
            raise ValueError('Source GPU worker ownership differs')
    official = read(ROOT / 'models/gemma-4-12B-it/generation_config.json')
    if {k: official[k] for k in ('do_sample', 'temperature', 'top_p', 'top_k')} != {
            'do_sample': True, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 64}:
        raise ValueError('Official sampling configuration changed')
    tag = base.new_tag('gemma-official-sampling')
    out, launch, logs = base.create_archive(ROOT, 'debug', tag)
    base.directory(out / 'inputs', 'Frozen development requests, official generation configuration and reference response metadata.')
    base.directory(out / 'results', 'Raw sampled tokens, full and streaming text, termination and repetition metrics.')
    for name in ('requests.json', 'worker.json'):
        shutil.copyfile(source / name, out / 'inputs' / name)
    shutil.copyfile(ROOT / 'models/gemma-4-12B-it/generation_config.json', out / 'inputs/official-generation-config.json')
    shutil.copyfile(ROOT / 'models/gemma-4-12B-it/README.md', out / 'inputs/official-model-card.md')
    shutil.copyfile(SELF, out / 'inputs/executed-script.py')
    # Keep the exact images and ordering; the source inputs are already sealed.
    original_smoke = Path(old['smoke_run'])
    references = [json.loads(line) for line in (original_smoke / 'results/responses.jsonl').read_text().splitlines()]
    base.write_json(out / 'inputs/short-reference-responses.json', references, exclusive=True)
    complete = [json.loads(line) for line in (source / 'results/responses.jsonl').open() if line.endswith('\n')]
    base.write_json(out / 'inputs/greedy-completed-responses.json', complete, exclusive=True)
    smoke_tag = base.new_tag('gemma-official-sampling-check')
    smoke, smoke_launch, smoke_logs = base.create_archive(ROOT, 'smoke', smoke_tag)
    base.directory(smoke / 'results', 'Two short native sampling outputs; not formal results.')
    deadline = (base.now() + timedelta(minutes=65)).isoformat()
    command = [sys.executable, '-B', '-u', str(SELF), 'execute', '--run-dir', str(out)]
    common = {'purpose': 'Test whether the official sampling defaults avoid the observed greedy thought loop on independent development inputs',
        'question': 'With FP32 and the same input held fixed, do official temperature/top-p/top-k sampling runs terminate with an action or repeat?',
        'official_sources': ['https://huggingface.co/google/gemma-4-12B-it/blob/707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7/generation_config.json',
                             'https://huggingface.co/google/gemma-4-12B-it#best-practices'],
        'source_run': str(source), 'source_controller': controller, 'source_worker': worker,
        'inputs': str(out / 'inputs/requests.json'), 'worker_config': str(out / 'inputs/worker.json'),
        'official_generation': official, 'sampling_seed': 1234, 'seed_policy': 'Reset all RNGs to 1234 before each input, including short checks',
        'gpu_uuids': old['gpu_uuids'], 'gpu_indices': old['gpu_indices'],
        'changed_conditions': ['do_sample: false -> true', 'temperature: greedy -> 1.0', 'top_p: inactive -> 0.95', 'top_k: inactive -> 64'],
        'retained_conditions': ['FP32 text', 'BF16 vision', 'TF32 disabled', 'thinking enabled', 'same input and image order',
                                'native Transformers generate', 'standard DynamicCache', '16/32 placement', 'efficient SDPA', 'repetition_penalty 1.0'],
        'scope': 'Official sampling parameters only. Official examples also show dtype=auto and image-before-text; those are not changed in this sampling isolation test.',
        'metrics': ['termination', 'tokens', 'closed_thought', 'valid_action', 'periodic_suffix', 'repeated_16gram_fraction'],
        'limitations': 'Two development inputs and one sampling seed each; exploratory, not a statistical success-rate estimate or performance benchmark',
        'automatic_retries': 0, 'script_sha256': base.sha256(SELF), **base.evidence(ROOT)}
    run = {**common, 'run_tag': tag, 'run_type': 'debug', 'logs': logs, 'launch_id': launch,
        'command': command, 'smoke_run': str(smoke), 'tmux_session': 'official-' + tag,
        'budget': {'deadline': deadline, 'wall_seconds': 3900, 'long_seconds': 3600, 'requests': 2, 'max_new_tokens': 8192, 'gpu_count': 2},
        'acceptance': 'Two validated outputs and summaries; EOS/length are outcomes. No automatic retry or expansion based on results.'}
    base.write_json(out / 'run.json', run, exclusive=True)
    smoke_run = {**common, 'run_tag': smoke_tag, 'run_type': 'smoke', 'logs': smoke_logs, 'launch_id': smoke_launch,
        'parent_run': str(out), 'command': [str(ROOT / 'envs/gemma/bin/python'), '-B', '-u', str(SELF), 'worker', '--run-dir', str(smoke)],
        'budget': {'wall_seconds': 600, 'requests': 2, 'max_new_tokens': 32, 'gpu_count': 2},
        'acceptance': 'Two finite native sampling outputs, streamed tokens equal returned tokens, exact shared input metadata and official effective generation parameters'}
    base.write_json(smoke / 'run.json', smoke_run, exclusive=True)
    base.write_json(out / 'reservation.json', {'group_index': 0, 'gpu_indices': run['gpu_indices'], 'gpu_uuids': run['gpu_uuids'],
        'diagnostic_run': str(out), 'release_status': logs['status'], 'deadline': deadline,
        'authorization': 'User requested official sampling parameters on the reserved diagnostic pair'}, exclusive=True)
    frozen = [out / 'run.json', smoke / 'run.json', SELF, ROOT / 'scripts/reproduction/analyze_balrog_outputs.py']
    frozen += [p for p in (out / 'inputs').iterdir() if p.is_file()]
    frozen += [Path(block['path']) for req in read(run['inputs']) for msg in req['messages'] if isinstance(msg['content'], list)
               for block in msg['content'] if block.get('type') == 'image']
    base.write_json(out / 'seal.json', {str(p.resolve()): base.sha256(p) for p in frozen}, exclusive=True)
    launcher = '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(ROOT)) + '\n'
    launcher += 'export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
    launcher += 'exec bash scripts/launch_job.sh ' + shlex.join([tag, logs['status'], *command]) + ' > ' + shlex.quote(logs['launcher']) + ' 2>&1\n'
    (out / 'launch.sh').write_text(launcher)
    for folder, typ, ls in [(out, 'debug', logs), (smoke, 'smoke', smoke_logs)]:
        base.index_run(ROOT, folder, typ, ls)
    print(json.dumps({'run_dir': str(out), 'smoke_run': str(smoke), 'tmux_session': run['tmux_session'], 'logs': logs}), flush=True)


def verify_evidence(run, current, *, worker=False):
    for key in ('source_hashes', 'protocol_hashes', 'worker_environment'):
        if current[key] != run[key]:
            raise ValueError('Source or environment changed: ' + key)
    expected = 'worker_environment' if worker else 'controller_environment'
    if current['controller_environment'] != run[expected]:
        raise ValueError('Executing interpreter does not match its role: ' + expected)


def verify(out, *, worker=False):
    run = read(out / 'run.json')
    parent = Path(run.get('parent_run', out))
    for path, digest in read(parent / 'seal.json').items():
        if base.sha256(path) != digest:
            raise ValueError('Frozen diagnostic input changed: ' + path)
    current = base.evidence(ROOT)
    verify_evidence(run, current, worker=worker)
    return run, parent


def write_status(run, code):
    with Path(run['logs']['status']).open('x') as handle:
        handle.write(f'exit_code={code}\nfinished_at={base.now().isoformat()}\n')


def sampling_config(loaded, official, max_new_tokens):
    config = deepcopy(loaded)
    for key, value in official.items():
        if key != 'transformers_version' and getattr(config, key) != value:
            raise ValueError('Loaded generation config differs from official: ' + key)
    # Transformers 5 represents unspecified generation defaults with None.
    # An absent penalty and 1.0 both disable repetition penalties; pass 1.0
    # explicitly so this retained condition is unambiguous in the snapshot.
    if config.repetition_penalty not in (None, 1.0):
        raise ValueError('Unexpected non-default repetition penalty')
    config.repetition_penalty = 1.0
    config.max_new_tokens = max_new_tokens
    return config


def execute(out):
    from sdbench.formal_run import _signals
    from scripts.decode.run_decode_matrix import wait_gpu
    run, _ = verify(out)
    child, held, stage, error, code = None, False, None, None, 1
    base.write_json(out / 'controller-started.json', {'pid': os.getpid(), 'started_at': base.now().isoformat()}, exclusive=True)
    try:
        remaining = datetime.fromisoformat(run['budget']['deadline']).timestamp() - time.time()
        if remaining <= 0:
            raise RuntimeError('Diagnostic deadline expired')
        with _signals(remaining):
            if run['source_controller'] is not None:
                old = read(Path(run['source_run']) / 'run.json')
                if Path(old['logs']['status']).exists():
                    raise ValueError('Old GPU reservation was already released')
                held = signal_owned(run['source_controller'], signal.SIGSTOP)
                if not held:
                    raise RuntimeError('Old CPU controller disappeared')
                state = Path(f"/proc/{run['source_controller']['pid']}/status").read_text()
                for _ in range(20):
                    if '\nState:\tT ' in state:
                        break
                    time.sleep(.05)
                    state = Path(f"/proc/{run['source_controller']['pid']}/status").read_text()
                else:
                    raise RuntimeError('CPU reservation controller did not stop')
                base.write_json(out / 'handoff.json', {'held_controller': run['source_controller'], 'stopped_worker': run['source_worker'],
                    'at': base.now().isoformat(), 'reason': 'User requested official sampling instead of the remaining greedy diagnostic',
                    'prior_progress': read(Path(run['source_run']) / 'live.json'),
                    'reservation': 'Old CPU controller remains stopped without GPU memory until this replacement reaps its GPU child'}, exclusive=True)
                signal_owned(run['source_worker'], signal.SIGTERM, process_group=True)
            with Path(run['logs']['wait']).open('x') as log:
                for uuid in run['gpu_uuids']:
                    wait_gpu(uuid, 42000, 300, log)
            for folder, seconds in [(Path(run['smoke_run']), 600), (out, run['budget']['long_seconds'])]:
                stage = read(folder / 'run.json')
                command = [str(ROOT / 'envs/gemma/bin/python'), '-B', '-u', str(SELF), 'worker', '--run-dir', str(folder)]
                worker_log = Path(stage['logs']['launcher'] if folder != out else stage['logs']['launcher'].removesuffix('.launcher.log') + '.worker.log')
                with worker_log.open('x') as log:
                    log.write(json.dumps({'command': command, 'started_at': base.now().isoformat()}) + '\n'); log.flush()
                    child = subprocess.Popen(command, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(run['gpu_uuids'])},
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    base.write_json(folder / 'worker-process.json', {'pid': child.pid, 'command': command, 'log': str(worker_log)}, exclusive=True)
                    result = child.wait(timeout=seconds)
                if folder != out:
                    write_status(stage, result)
                if result or not read(folder / 'summary.json')['check_passed']:
                    raise RuntimeError('Sampling stage failed: ' + str(folder))
            code = 0
    except BaseException as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)}
        traceback.print_exc()
    finally:
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=20)
        # Resume only after the replacement GPU process is confirmed dead.
        if held:
            resumed = signal_owned(run['source_controller'], signal.SIGCONT)
            base.write_json(out / 'reservation-return.json', {'resumed_old_controller': resumed, 'at': base.now().isoformat()}, exclusive=True)
        for folder in [out] + ([Path(run['smoke_run'])] if stage and stage['run_type'] == 'smoke' else []):
            metadata = read(folder / 'run.json')
            if not (folder / 'summary.json').exists():
                base.write_json(folder / 'summary.json', {'run_tag': metadata['run_tag'], 'run_type': metadata['run_type'],
                    'check_passed': False, 'exit_code': code, 'error': error, 'finished_at': base.now().isoformat(), 'logs': metadata['logs']}, exclusive=True)
            if folder != out and not Path(metadata['logs']['status']).exists():
                write_status(metadata, child.returncode if child else code)
        base.write_json(out / 'controller-summary.json', {'exit_code': code, 'error': error, 'finished_at': base.now().isoformat()}, exclusive=True)
    return code


def worker(out):
    from sdbench.backends.gemma import GemmaBackend, render_tool_observations
    from sdbench.backends.gemma_decode import FiniteLogitsProcessor
    from sdbench.runtime import prepare_messages, json_digest
    from sdbench.formal_run import _signals
    from scripts.reproduction.analyze_balrog_outputs import text_metrics, periodic_suffix
    from sdbench.balrog_sglang import parse_action
    import torch
    from transformers import DynamicCache, set_seed
    from transformers.generation.streamers import BaseStreamer
    run, parent = verify(out, worker=True)
    references = read(parent / 'inputs/short-reference-responses.json')
    source_meta = read(Path(run['source_run']) / 'run.json')['development_inputs']
    ref = {r['response']['request']['task_id']: r['response']['metadata']['comparison'] for r in references}
    records, error, code, streamer = [], None, 1, None
    base.write_json(out / 'started.json', {'pid': os.getpid(), 'started_at': base.now().isoformat()}, exclusive=True)
    try:
        with _signals(run['budget']['wall_seconds']):
            backend = GemmaBackend(read(run['worker_config']))
            original = backend.target.forward
            @wraps(original)
            def forward(*args, **kwargs):
                with backend.placement.forward_scope():
                    return original(*args, **kwargs)
            backend.target.forward = forward
            config = sampling_config(backend.target.generation_config, run['official_generation'], run['budget']['max_new_tokens'])
            base.write_json(out / 'effective-generation-config.json', config.to_dict(), exclusive=True)
            requests = read(run['inputs'])
            class Stream(BaseStreamer):
                def __init__(self, index, request):
                    self.first, self.tokens, self.index, self.request = True, [], index, request
                    self.save()

                def put(self, value):
                    if self.first:
                        self.first = False
                        return
                    self.tokens.extend(value.detach().cpu().reshape(-1).tolist())
                    if len(self.tokens) % 64 == 0:
                        self.save()

                def end(self):
                    self.save()

                def save(self):
                    text = backend.processor.tokenizer.decode(self.tokens, skip_special_tokens=False)
                    path = out / 'results' / f'{self.index}-stream.txt'
                    path.write_text(text)
                    base.write_json(out / 'live.json', {'stage': 'generating', 'request_id': self.request['request_id'],
                        'task_id': self.request['task_id'], 'generated_tokens': len(self.tokens), 'max_new_tokens': config.max_new_tokens,
                        'partial_text': str(path), 'updated_at': base.now().isoformat(), 'pid': os.getpid()})
            with (out / 'results/responses.jsonl').open('x') as handle:
                for index, request in enumerate(requests):
                    request = deepcopy(request)
                    request['request_id'] = run['run_tag'] + ':' + request['task_id']
                    request['generation'] = {**run['official_generation'], 'max_new_tokens': config.max_new_tokens, 'repetition_penalty': 1.0}
                    messages, images = prepare_messages(request['messages'])
                    messages, converted = render_tool_observations(messages, native_tool_protocol=False)
                    inputs = backend.processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors='pt',
                        add_generation_prompt=True, enable_thinking=True,
                        processor_kwargs={'padding': False, 'truncation': False, 'return_mm_token_type_ids': True})
                    tensors = {key: {'shape': list(inputs[key].shape), 'dtype': str(inputs[key].dtype),
                        'sha256': hashlib.sha256(inputs[key].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}
                        for key in ('pixel_values', 'image_position_ids', 'mm_token_type_ids') if key in inputs}
                    comparison = {'target_revision': backend.config['target_revision'], 'dtype': backend.dtype_name,
                        'vision_dtype': backend.vision_dtype_name, 'allow_tf32_matmul': bool(torch.backends.cuda.matmul.allow_tf32),
                        'allow_tf32_cudnn': bool(torch.backends.cudnn.allow_tf32), 'float32_matmul_precision': torch.get_float32_matmul_precision(),
                        'attention': backend.attention, 'sdpa_backend': backend.config['sdpa_backend'],
                        'input_token_ids_sha256': json_digest(inputs['input_ids'].tolist()), 'chat_template_sha256': json_digest(backend.processor.chat_template),
                        'images': images, 'processed_image_tensors': tensors, 'enable_thinking': True, 'target_placement': backend.placement.metadata}
                    if any(ref[request['task_id']][key] != value for key, value in comparison.items()):
                        raise ValueError('Shared input/precision/placement differs from the greedy reference')
                    inputs = inputs.to(backend.device)
                    input_len = inputs['input_ids'].shape[1]
                    if input_len + config.max_new_tokens > backend.config['max_context_tokens']:
                        raise ValueError('Context budget exceeded')
                    streamer = Stream(index, request)
                    set_seed(run['sampling_seed'])
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    with torch.inference_mode(), backend._attention_context():
                        output = backend.target.generate(**inputs, generation_config=config, past_key_values=DynamicCache(),
                            streamer=streamer, logits_processor=[FiniteLogitsProcessor()])
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    tokens = output[0, input_len:].tolist()
                    if tokens != streamer.tokens or not 0 < len(tokens) <= config.max_new_tokens:
                        raise ValueError('Streaming tokens differ from returned output')
                    text = backend.processor.tokenizer.decode(tokens, skip_special_tokens=False)
                    stop = 'eos' if tokens[-1] in config.eos_token_id else 'length'
                    if stop == 'length' and len(tokens) != config.max_new_tokens:
                        raise ValueError('Unexpected early generation stop')
                    actions = next(item['metadata']['actions'] for item in source_meta if request['task_id'].startswith(item['game'] + '-dev-'))
                    final = text.split('<channel|>', 1)[1] if '<channel|>' in text else ''
                    for marker in ('<eos>', '<|turn>', '<turn|>'):
                        final = final.replace(marker, '')
                    action = parse_action(final, actions)
                    invalid = None if action is not None else 'No single valid final action'
                    response = {'request_id': request['request_id'], 'request': request, 'status': 'ok', 'method': 'native_official_sampling',
                        'seed': run['sampling_seed'], 'output_token_ids': tokens, 'output_text': text, 'stop_reason': stop,
                        'model_seconds_with_debug_streaming': elapsed, 'metadata': {'comparison': comparison, 'versions': backend.versions,
                        'generation_config': config.to_dict(), 'cache_implementation': 'transformers.DynamicCache', 'ar_implementation': 'native_generate'},
                        'text_metrics': text_metrics(text), 'periodic_suffix': periodic_suffix(tokens),
                        'action': action, 'invalid_action_reason': invalid, 'input_matches_greedy_reference': True}
                    if run['run_type'] == 'debug':
                        short = [json.loads(line)['response'] for line in (Path(run['smoke_run']) / 'results/responses.jsonl').read_text().splitlines()][index]
                        response['short_prefix_reproducible'] = tokens[:len(short['output_token_ids'])] == short['output_token_ids']
                    handle.write(json.dumps({'response': response}, allow_nan=False) + '\n'); handle.flush()
                    (out / 'results' / f'{index}-official.txt').write_text(text)
                    records.append(response)
                    print(json.dumps({'completed': request['task_id'], 'tokens': len(tokens), 'stop_reason': stop, 'action': action,
                                      'at': base.now().isoformat()}), flush=True)
                    del output, inputs
                    backend.release_idle_resources()
            code = 0
    except BaseException as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)}
        traceback.print_exc()
        if streamer is not None:
            streamer.save()
    finally:
        base.write_json(out / 'summary.json', {'run_tag': run['run_tag'], 'run_type': run['run_type'], 'check_passed': code == 0,
            'exit_code': code, 'completed_responses': len(records), 'error': error, 'logs': run['logs'], 'finished_at': base.now().isoformat(),
            'metrics': [{k: r[k] for k in ('request_id', 'seed', 'stop_reason', 'action', 'invalid_action_reason', 'text_metrics', 'periodic_suffix',
                                          'input_matches_greedy_reference')} | {'tokens': len(r['output_token_ids']),
                'short_prefix_reproducible': r.get('short_prefix_reproducible')} for r in records]}, exclusive=True)
        base.write_json(out / 'live.json', {'stage': 'completed' if code == 0 else 'failed', 'completed_responses': len(records),
            'exit_code': code, 'updated_at': base.now().isoformat()}, )
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare', 'launch', 'execute', 'worker'))
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--source-controller-pid', type=int)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.source_run.resolve(), args.source_controller_pid); return 0
    out = args.run_dir.resolve()
    if args.mode == 'execute':
        return execute(out)
    if args.mode == 'worker':
        return worker(out)
    run, _ = verify(out)
    if Path(run['logs']['launcher']).exists():
        raise ValueError('Already launched')
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT), 'bash', str(out / 'launch.sh')], check=True)
    print(json.dumps({'run_dir': str(out), 'tmux_session': run['tmux_session'], 'logs': run['logs']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
