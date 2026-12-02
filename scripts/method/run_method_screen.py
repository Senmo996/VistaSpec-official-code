"""GPU screening of drafter variants on frozen multimodal-agent requests (Qwen2.5-VL-7B, or Qwen3-VL-8B with EAGLE-3).

prepare --run-type smoke|debug|formal --variants SET [--tasks N] [--offsets FILE]
execute --run-dir DIR

Generalizes run_context_policy.py: the variant set is stored in run.json (method, backend and extra worker
config per variant), so context policies, the visual-history feature offset and their combinations are
compared in one run. The target and its full context are identical in every variant; every output must
equal AR token for token. Inputs: late BALROG / Sokoban turns of the frozen trajectories (first N tasks
of each benchmark), the same requests as run_context_policy.py.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from scripts.method.run_context_policy import BALROG_RUN, LATE, freeze_inputs as freeze_greedy
from scripts.multimodal_transfer.stage2_history import measurement
from sdbench.client import StreamWorkerClient, WorkerError, WorkerResponseError

SCREEN_TASKS = 12  # tasks per benchmark used for screening and tuning
MAX_RESTARTS = 2  # worker restarts per variant and lane after a CUDA fault
HIVIS, AGENT, RECTIFY = 'qwen-hivis-long', 'qwen-agent-draft', 'qwen-agent-rectifier'
QWEN3VL, AGENT_MSD = 'qwen3vl-eagle3', 'qwen-agent-msd'
QWEN3VL_RETURN = 'qwen3vl-eagle3-return'  # EAGLE-3 on Qwen3-VL with crop + position compaction (qwen3vl_return.py)
RECTIFY_CROP, MSD_CROP = 'qwen-agent-rectifier-crop', 'qwen-agent-msd-crop'  # turn-aware context by cropping (agent_crop.py)
RETURN, MSD_RETURN = 'qwen-agent-return', 'qwen-agent-msd-return'  # crop + position compaction (+ visual rectifier), agent_return.py
# MSD on Qwen2.5-VL: same target code and settings as the HiViS workers, the MSD drafter and its declared
# 32768-position limit (late BALROG/Sokoban requests stay below 21k tokens).
MSD_DRAFT = dict(draft_path=str(ROOT / 'models/MSD-Qwen2.5-VL-7B-Instruct'), draft_revision='20715f9fee2a1b309b1a0a949ca71b530631fbc2',
                 max_context_tokens=65535)  # agent histories exceed the drafter's declared 32768; see agent_msd.py
PYTHON = {QWEN3VL: 'envs/gemma/bin/python', QWEN3VL_RETURN: 'envs/gemma/bin/python'}  # Qwen3-VL needs transformers>=4.57; every other backend runs in qwen-msd
QWEN3VL_WORKER = dict(model_id='Qwen/Qwen3-VL-8B-Instruct', target_path=str(ROOT / 'models/Qwen3-VL-8B-Instruct'),
                      target_revision='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',
                      draft_path=str(ROOT / 'models/EAGLE3-Qwen3-VL-8B-AQ-MedAI'), draft_revision='29ffa460d80e1d88a015902ae0333ff87ffe3184',
                      device='cuda:0', dtype='float32', attention='eager', max_context_tokens=65535, min_pixels=3136,
                      max_pixels=262144, total_token=59, depth=5, top_k=10, target_split_layer=14, prefill_chunk_size=512)


# Files whose code decides a measurement, per backend: a row is reused only if all of them are unchanged.
_COMMON = ['sdbench/runtime.py', 'sdbench/contracts.py', 'sdbench/stream_worker.py', 'sdbench/client.py', 'sdbench/repetition.py',
           'sdbench/metrics.py', 'scripts/multimodal_transfer/stage2_history.py']
_Q25 = ['sdbench/backends/qwen.py', 'sdbench/backends/msd.py', 'sdbench/backends/hivis.py', 'sdbench/backends/qwen_placement.py',
        'sdbench/backends/round_cache.py']
EXEC_FILES = {
    HIVIS: _Q25, AGENT: _Q25 + ['sdbench/backends/agent_draft.py'],
    RECTIFY: _Q25 + ['sdbench/backends/agent_draft.py', 'sdbench/backends/agent_rectifier.py'],
    AGENT_MSD: _Q25 + ['sdbench/backends/agent_draft.py', 'sdbench/backends/agent_msd.py'],
    RECTIFY_CROP: _Q25 + ['sdbench/backends/agent_draft.py', 'sdbench/backends/agent_rectifier.py', 'sdbench/backends/agent_msd.py',
                         'sdbench/backends/agent_crop.py'],
    MSD_CROP: _Q25 + ['sdbench/backends/agent_draft.py', 'sdbench/backends/agent_rectifier.py', 'sdbench/backends/agent_msd.py',
                      'sdbench/backends/agent_crop.py'],
    RETURN: _Q25 + ['sdbench/backends/agent_draft.py', 'sdbench/backends/agent_rectifier.py', 'sdbench/backends/agent_msd.py',
                    'sdbench/backends/agent_crop.py', 'sdbench/backends/agent_return.py'],
    MSD_RETURN: _Q25 + ['sdbench/backends/agent_draft.py', 'sdbench/backends/agent_rectifier.py', 'sdbench/backends/agent_msd.py',
                        'sdbench/backends/agent_crop.py', 'sdbench/backends/agent_return.py'],
    QWEN3VL: ['sdbench/backends/qwen.py', 'sdbench/backends/hivis.py', 'sdbench/backends/agent_draft.py',
              'sdbench/backends/qwen3vl_eagle3.py', 'sdbench/backends/eagle3_draft.py'],
    QWEN3VL_RETURN: ['sdbench/backends/qwen.py', 'sdbench/backends/hivis.py', 'sdbench/backends/agent_draft.py',
                     'sdbench/backends/qwen3vl_eagle3.py', 'sdbench/backends/eagle3_draft.py', 'sdbench/backends/qwen3vl_return.py'],
}

MEASURED_TURNS = dict(LATE, crafter=LATE['balrog'], osworld=[41, 42, 43, 44])  # late turns per benchmark (same as for Qwen2.5-VL); osworld: tasks of at least 45 steps
# Early turns for the degradation check (--phase early); tasks stay those eligible for the late turns.
EARLY_TURNS = {'balrog': [0, 2, 4, 6], 'crafter': [0, 2, 4, 6], 'sokoban': [0, 1, 2, 3]}
# Whole-trajectory phase: per trajectory of T turns, the midpoints of TRAJECTORY_SAMPLES equal strata of turns 0..T-1
# (systematic sample; 4, 12, ..., 60 for T = 64). Each sampled turn stands for T / samples turns.
TRAJECTORY_SAMPLES = 8


def trajectory_turns(n_turns, samples=TRAJECTORY_SAMPLES):
    turns = sorted({(2 * k + 1) * n_turns // (2 * samples) for k in range(samples)})
    if len(turns) != samples:
        raise ValueError(f'A trajectory of {n_turns} turns is too short for {samples} samples')
    return turns


def gui_trajectory(rows):
    """All GUI-Odyssey requests of an episode, cut from its last frozen request: the request of step t is the system
    prompt, steps 0..t-1 with their actions and the step-t screenshot (as build_gui_odyssey.requests_for builds it).
    The final COMPLETE/IMPOSSIBLE step has no frozen request, so the trajectory is steps 0..L-2."""
    last = max(rows, key=lambda r: r['turn_id'])
    out = {}
    for t in range(last['turn_id'] + 1):
        req = {k: v for k, v in last.items() if k != 'reference_action'}
        req.update(messages=last['messages'][:2 * t + 2], turn_id=t, request_id=last['request_id'].rsplit('/', 1)[0] + f'/turn-{t:03d}')
        user = req['messages'][-1]
        if user['role'] != 'user' or not user['content'][0]['text'].endswith(f'Step {t} screenshot:'):
            raise ValueError(f'Unexpected GUI-Odyssey request layout at step {t} of {last["task_id"]}')
        reference = last['messages'][2 * t + 2]['content'] if t < last['turn_id'] else f'<|FINAL|>{last["reference_action"]}<|END|>'
        out[t] = (req, reference.removeprefix('<|FINAL|>').removesuffix('<|END|>'))
    for r in rows:  # the frozen requests must equal the ones cut here, byte for byte
        if {k: v for k, v in r.items() if k != 'reference_action'} != out[r['turn_id']][0] or r['reference_action'] != out[r['turn_id']][1]:
            raise ValueError(f'Cut request differs from the frozen one at step {r["turn_id"]} of {r["task_id"]}')
    return out


def freeze_sources(out, sources, n_tasks, skip=0, exclude=(), phase='late', samples=TRAJECTORY_SAMPLES, prior_tasks=None, caps=None):
    """Inputs from other frozen data: rollout manifests (scripts/method/rollout_agent.py freeze) for balrog,
    crafter, sokoban and osworld, or GUI-Odyssey evaluation.jsonl (scripts/method/build_gui_odyssey.py). Per benchmark:
    the first n_tasks eligible tasks in rank order after skipping `skip` eligible ones and any id in `exclude`.
    Eligibility is that of the late turns in every phase, so all phases measure the same tasks.
    sources: {benchmark: path} or a list of (benchmark, path) pairs. A benchmark may have several sources (main tables
    grow to 50 tasks, user 2026-11-12): they fill its n_tasks in the given order. Only its first source holds the
    screening tasks, so `skip` applies to that source alone; caps[benchmark] limits the tasks taken from the first source.
    prior_tasks: tasks already frozen into this run (inputs.jsonl is then appended to); their benchmarks count as having
    used their first source."""
    tasks, items, exclude, caps = list(prior_tasks or []), [], set(exclude), caps or {}
    taken = Counter(t['benchmark'] for t in tasks)
    started = set(taken)  # benchmarks whose first source is used
    pairs = list(sources.items()) if isinstance(sources, dict) else list(sources)
    with (out / 'inputs.jsonl').open('x' if prior_tasks is None else 'a') as stream:
        for bench, path in pairs:
            path = Path(path)
            first = bench not in started
            started.add(bench)
            want = n_tasks - taken[bench]
            if first and bench in caps:
                want = min(want, caps[bench])
            bskip = skip if first else 0
            if want <= 0:
                continue
            if bench == 'gui-odyssey':
                if phase == 'early':
                    raise ValueError('GUI-Odyssey has no early-phase inputs')
                by_task = {}
                for line in path.open():
                    r = json.loads(line)
                    by_task.setdefault(r['task_id'], []).append(r)
                chosen = [t for t in by_task if t not in exclude][bskip:bskip + want]
                taken[bench] += len(chosen)
                for rank, task_id in enumerate(chosen):
                    key = 'gui-odyssey/' + task_id
                    tasks.append(dict(key=key, benchmark=bench, rank=rank, task_id=task_id, game='gui-odyssey', allowed_actions=[],
                                      source_success=None, source_termination=None))
                    if phase == 'late':
                        picked = [({k: v for k, v in r.items() if k != 'reference_action'}, r['reference_action']) for r in by_task[task_id]]
                        extra = {}
                    else:
                        cut = gui_trajectory(by_task[task_id])
                        turns = trajectory_turns(len(cut), samples)
                        picked = [cut[t] for t in turns]
                        extra = dict(weight=len(cut) / len(turns), trajectory_turns=len(cut))
                    for req, reference in picked:
                        item = dict(source_request_id=req['request_id'], conditions={'full_history': req},
                                    source_output=dict(token_ids=None, stop_reason=None), reference_action=reference)
                        stream.write(json.dumps(dict(key=key, turn=req['turn_id'], item=item)) + '\n')
                        items.append(dict(key=key, turn=req['turn_id'], phase=phase, benchmark=bench, **extra))
                continue
            manifest = json.loads(path.read_text())
            turns = MEASURED_TURNS[bench]
            eligible = [t for t in sorted(manifest['tasks'], key=lambda t: t['rank']) if t['turns'] > max(turns)][bskip:]
            known = {t['key'] for t in tasks}
            for t in [t for t in eligible if t['task_id'] not in exclude and f'{bench}/' + t['task_id'] not in known][:want]:
                taken[bench] += 1
                key = f'{bench}/' + t['task_id']
                tasks.append(dict(t, key=key, benchmark=bench, rank=len(tasks), game=t.get('game', bench)))  # sokoban manifests have no game field
                lines = [json.loads(l) for l in open(t['task_file'])]
                extra = {}
                if phase == 'trajectory':
                    if len(lines) != t['turns'] or [l['conditions']['full_history']['turn_id'] for l in lines] != list(range(len(lines))):
                        raise ValueError(f'Frozen turns of {key} do not cover its trajectory')
                    picked = trajectory_turns(len(lines), samples)
                    extra = dict(weight=len(lines) / len(picked), trajectory_turns=len(lines))
                else:
                    picked = turns if phase == 'late' else EARLY_TURNS[bench]
                for turn in picked:
                    stream.write(json.dumps(dict(key=key, turn=turn, item=lines[turn])) + '\n')
                    items.append(dict(key=key, turn=turn, phase=phase, benchmark=bench, **extra))
    write(out / 'tasks.json', tasks, exclusive=True)
    return tasks, items


def offset(path, law='log_images', scope='generated'):
    return {'draft_feature_offset': {'path': str(path), 'benchmark': 'auto', 'law': law, 'scope': scope}}


MNN = {'draft_path': str(ROOT / 'models/EAGLE3-Qwen3-VL-8B-taobao-mnn'), 'draft_revision': '6aa70d2eb79a30eb267b612ab19bf7945b631732'}


# Decision rules of check sets, fixed before their runs and copied into run.json.
_C2_RULE = ('Per benchmark, whole-trajectory weighted mean accepted length per drafting cycle, {new} against {old} on the '
            'same screening requests. Position compaction (C2) is kept for this drafter, as the one position rule of ReTurn, '
            'if it lowers the accepted length by no more than 2% on every benchmark and every output equals AR; it is '
            'reported as helping on a benchmark only where it raises the accepted length by at least 2%. Otherwise C2 is '
            'dropped for this drafter and the method states where compaction applies.')
DECISIONS = {'msd-compact-check': _C2_RULE.format(new='msd_return', old='msd_recent2_crop'),
             'qwen3vl-compact-check': _C2_RULE.format(new='eagle3_mnn_return', old='eagle3_mnn_recent2_crop')}


def variant_sets(offsets, rectifier=None, visual_rectifier=None, msd_visual_rectifier=None):
    recent2 = {'draft_turn_policy': {'observations': 2, 'replies': 2}}
    compact = dict(recent2, draft_position_compaction=True)

    def vcr(variant):
        return dict(compact, draft_visual_rectifier={'path': str(visual_rectifier), 'variant': variant})
    msd_full = dict(compact, draft_visual_rectifier={'path': str(msd_visual_rectifier), 'variant': 'visual'})
    return {
        'return-check': {  # smoke/debug: ReTurn components on HiViS and MSD (lossless and code paths)
            'ar': ('ar', HIVIS, {}),
            'recent2_crop': ('hivis', RECTIFY_CROP, recent2),
            'return_compact': ('hivis', RETURN, compact),
            'return': ('hivis', RETURN, vcr('visual')),
            'msd_recent2_crop': ('msd', MSD_CROP, recent2),
            'msd_return': ('msd', MSD_RETURN, compact),
        },
        'msd-compact-check': {  # debug: position compaction (C2) on MSD after the tree-position fix (screening tasks)
            'ar': ('ar', HIVIS, {}),
            'msd_recent2_crop': ('msd', MSD_CROP, recent2),
            'msd_return': ('msd', MSD_RETURN, compact),
        },
        'qwen3vl-compact-check': {  # smoke/debug: position compaction (C2) on the Qwen3-VL taobao-mnn head (screening tasks)
            'ar': ('ar', QWEN3VL, {}),
            'eagle3_mnn_recent2_crop': ('eagle3', QWEN3VL, dict(MNN, **recent2, draft_turn_crop=True)),
            'eagle3_mnn_return': ('eagle3', QWEN3VL_RETURN, dict(MNN, **recent2, draft_turn_crop=True, draft_position_compaction=True)),
        },
        'main-return': {  # main table with ReTurn; ar/hivis/recent2_crop/msd/msd_recent2_crop equal 'main-crop-context' (reusable)
            'ar': ('ar', HIVIS, {}),
            'hivis': ('hivis', HIVIS, {}),
            'recent2_crop': ('hivis', RECTIFY_CROP, recent2),
            'return_compact': ('hivis', RETURN, compact),
            # C3 = visually conditioned rectifier (user decision 2026-11-11: the method uses the attention-conditioned gate)
            'return': ('hivis', RETURN, vcr('visual')),
            'msd': ('msd', AGENT_MSD, {}),
            # MSD is not the main configuration: original and the full method only (C2 kept after debug 024a2a; the
            # 7cd941 drop came from a since-fixed tree-position bug)
            'msd_return': ('msd', MSD_RETURN, msd_full),
        },
        'main-return-table': {  # tasks added for the 50-task main table (user 2026-11-12): main rows only, configs equal 'main-return'
            'ar': ('ar', HIVIS, {}),
            'hivis': ('hivis', HIVIS, {}),
            'return': ('hivis', RETURN, vcr('visual')),
            'msd': ('msd', AGENT_MSD, {}),
            'msd_return': ('msd', MSD_RETURN, msd_full),
        },
        'msd-return-check': {  # smoke/debug: MSD with C1+C2 and with the full method (visual rectifier code path)
            'ar': ('ar', HIVIS, {}),
            'msd_return_compact': ('msd', MSD_RETURN, compact),
            'msd_return': ('msd', MSD_RETURN, msd_full),
        },
        'offset': {
            'ar': ('ar', HIVIS, {}),
            'hivis': ('hivis', HIVIS, {}),
            'offset_gen': ('hivis', AGENT, offset(offsets)),
            'offset_all': ('hivis', AGENT, offset(offsets, scope='all')),
            'offset_const': ('hivis', AGENT, offset(offsets, law='constant')),
            'recent2': ('hivis', HIVIS, recent2),
            'recent2_offset': ('hivis', AGENT, dict(recent2, **offset(offsets))),
        },
        'rectifier': {
            'ar': ('ar', HIVIS, {}),
            'hivis': ('hivis', HIVIS, {}),
            'rectifier': ('hivis', RECTIFY, {'draft_feature_rectifier': {'path': str(rectifier), 'scope': 'generated'}}),
            'recent2': ('hivis', HIVIS, recent2),
            'recent2_rectifier': ('hivis', RECTIFY, dict(recent2, draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
        },
        'qwen3vl': {  # before the Qwen3-VL rectifier exists
            'ar': ('ar', QWEN3VL, {}),
            'eagle3': ('eagle3', QWEN3VL, {}),
            'eagle3_recent2': ('eagle3', QWEN3VL, recent2),
        },
        'qwen3vl-method': {  # needs a rectifier trained on Qwen3-VL calibration pairs
            'ar': ('ar', QWEN3VL, {}),
            'eagle3': ('eagle3', QWEN3VL, {}),
            'eagle3_recent2': ('eagle3', QWEN3VL, recent2),
            'eagle3_rectifier': ('eagle3', QWEN3VL, {'draft_feature_rectifier': {'path': str(rectifier), 'scope': 'generated'}}),
            'eagle3_recent2_rectifier': ('eagle3', QWEN3VL, dict(recent2, draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
        },
        'qwen3vl-mnn-method': {  # debug: the method on the taobao-mnn head, the Qwen3-VL drafter that degrades on late turns
            'ar': ('ar', QWEN3VL, {}),
            'eagle3_mnn': ('eagle3', QWEN3VL, MNN),
            'eagle3_mnn_recent2': ('eagle3', QWEN3VL, dict(MNN, **recent2)),
            'eagle3_mnn_rectifier': ('eagle3', QWEN3VL, dict(MNN, draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
            'eagle3_mnn_recent2_rectifier': ('eagle3', QWEN3VL, dict(MNN, **recent2, draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
        },
        'qwen3vl-mnn-main': {  # formal whole-trajectory table for Qwen3-VL: original mnn head and the full method (cropped context)
            'ar': ('ar', QWEN3VL, {}),
            'eagle3_mnn': ('eagle3', QWEN3VL, MNN),
            'eagle3_mnn_recent2_rectifier': ('eagle3', QWEN3VL, dict(MNN, **recent2, draft_turn_crop=True,
                                                                     draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
        },
        'qwen3vl-main-return': {  # main table for Qwen3-VL with ReTurn: original mnn head and the full method (C1+C2+C3).
            # --visual-rectifier is the file trained for this drafter (b0a805: +0.40 macro top-1, no benchmark lower; adopted
            # by user decision 2026-11-12, any gain without a drop counts)
            'ar': ('ar', QWEN3VL, {}),
            'eagle3_mnn': ('eagle3', QWEN3VL, MNN),
            'eagle3_mnn_return': ('eagle3', QWEN3VL_RETURN, dict(MNN, **recent2, draft_turn_crop=True, draft_position_compaction=True,
                                                                  draft_visual_rectifier={'path': str(visual_rectifier), 'variant': 'visual'})),
        },
        'qwen3vl-context': {  # debug: which drafter context policy suits EAGLE-3 on Qwen3-VL (screening tasks only)
            'ar': ('ar', QWEN3VL, {}),
            'eagle3': ('eagle3', QWEN3VL, {}),
            'eagle3_recent2': ('eagle3', QWEN3VL, recent2),
            'eagle3_recent8': ('eagle3', QWEN3VL, {'draft_turn_policy': {'observations': 8, 'replies': 8}}),
            'eagle3_obs2': ('eagle3', QWEN3VL, {'draft_turn_policy': {'observations': 2, 'replies': None}}),
            'eagle3_obs0': ('eagle3', QWEN3VL, {'draft_turn_policy': {'observations': 0, 'replies': None}}),
        },
        'qwen3vl-drafters': {  # debug: early-versus-late degradation of the two public Qwen3-VL EAGLE-3 heads
            'ar': ('ar', QWEN3VL, {}),
            'eagle3': ('eagle3', QWEN3VL, {}),
            'eagle3_mnn': ('eagle3', QWEN3VL, MNN),
        },
        'msd-main': {  # formal: MSD and the full method only (component ablations are run on HiViS)
            'ar': ('ar', HIVIS, {}),
            'msd': ('msd', AGENT_MSD, {}),
            'msd_recent2_rectifier': ('msd', AGENT_MSD, dict(recent2, draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
        },
        'main': {  # main table: both Qwen2.5-VL drafters, original and with the full method, against one AR baseline
            'ar': ('ar', HIVIS, {}),
            'hivis': ('hivis', HIVIS, {}),
            'recent2_rectifier': ('hivis', RECTIFY, dict(recent2, draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
            'msd': ('msd', AGENT_MSD, {}),
            'msd_recent2_rectifier': ('msd', AGENT_MSD, dict(recent2, draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
        },
        'crop-check': {  # smoke/debug: turn-aware context as mask (current) versus crop (agent_crop.py) on the same requests
            'ar': ('ar', HIVIS, {}),
            'recent2': ('hivis', HIVIS, recent2),
            'recent2_crop': ('hivis', RECTIFY_CROP, recent2),
            'msd_recent2': ('msd', AGENT_MSD, recent2),
            'msd_recent2_crop': ('msd', MSD_CROP, recent2),
        },
        'main-crop': {  # main table with the cropped drafter context; ar/hivis/msd configs equal those of 'main' (reusable)
            'ar': ('ar', HIVIS, {}),
            'hivis': ('hivis', HIVIS, {}),
            'recent2_rectifier': ('hivis', RECTIFY_CROP, dict(recent2, draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
            'msd': ('msd', AGENT_MSD, {}),
            'msd_recent2_rectifier': ('msd', MSD_CROP, dict(recent2, draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
        },
        'qwen3vl-crop-check': {  # smoke/debug: Qwen3-VL mnn head, turn-aware context as mask versus crop
            'ar': ('ar', QWEN3VL, {}),
            'eagle3_mnn_recent2': ('eagle3', QWEN3VL, dict(MNN, **recent2)),
            'eagle3_mnn_recent2_crop': ('eagle3', QWEN3VL, dict(MNN, **recent2, draft_turn_crop=True)),
        },
        'main-crop-context': {  # turn-aware context alone (cropped, no rectifier) next to the reusable baselines; --rectifier
            # only selects the same evaluation tasks as the run whose baselines are reused (calibration tasks are excluded)
            'ar': ('ar', HIVIS, {}),
            'hivis': ('hivis', HIVIS, {}),
            'recent2_crop': ('hivis', RECTIFY_CROP, recent2),
            'msd': ('msd', AGENT_MSD, {}),
            'msd_recent2_crop': ('msd', MSD_CROP, recent2),
        },
        'main-baselines': {  # the baseline rows of 'main' alone (AR, original HiViS and MSD), to be reused by 'main' runs
            'ar': ('ar', HIVIS, {}),
            'hivis': ('hivis', HIVIS, {}),
            'msd': ('msd', AGENT_MSD, {}),
        },
        'qwen3vl-diag': {  # smoke/debug only: which target features and image rows the community drafter expects
            'ar': ('ar', QWEN3VL, {}),
            'eagle3': ('eagle3', QWEN3VL, {}),
            'eagle3_zero_image': ('eagle3', QWEN3VL, {'zero_image_features': True}),
            'eagle3_layers_shift': ('eagle3', QWEN3VL, {'aux_layers': [1, 17, 32]}),
        },
        'msd': {
            'ar': ('ar', HIVIS, {}),
            'msd': ('msd', AGENT_MSD, {}),
            'msd_recent2': ('msd', AGENT_MSD, recent2),
            'msd_rectifier': ('msd', AGENT_MSD, {'draft_feature_rectifier': {'path': str(rectifier), 'scope': 'generated'}}),
            'msd_recent2_rectifier': ('msd', AGENT_MSD, dict(recent2, draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
        },
        'final': {
            'ar': ('ar', HIVIS, {}),
            'hivis': ('hivis', HIVIS, {}),
            'window2k': ('hivis', HIVIS, {'draft_attention_window': {'sink': 1024, 'recent': 1024}}),
            'current': ('hivis', HIVIS, {'draft_turn_policy': {'observations': 0, 'replies': 0}}),
            'recent2': ('hivis', HIVIS, recent2),
            'rectifier': ('hivis', RECTIFY, {'draft_feature_rectifier': {'path': str(rectifier), 'scope': 'generated'}}),
            'recent2_rectifier': ('hivis', RECTIFY, dict(recent2, draft_feature_rectifier={'path': str(rectifier), 'scope': 'generated'})),
        },
    }


def find_reusable(out, run, sources):
    """Rows of earlier runs that this run would reproduce exactly: same request, same worker config and unchanged
    execution code of that backend. They are copied, not run again. The GPU pair may differ (user 2026-11-12): all
    GPUs are A40, and the same request timed on another pair differs no more than on the same pair across runs
    (median 0.1% vs 0.2%); the source pair is kept in reused_from."""
    import hashlib
    def key_of(item):
        return hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
    mine = {(r['key'], r['turn']): key_of(r['item']) for r in map(json.loads, (out / 'inputs.jsonl').open())}
    rows, record = [], []
    taken = set()
    for src in sources:
        src = Path(src).resolve()
        srun = json.loads((src / 'run.json').read_text())
        theirs = {(r['key'], r['turn']): key_of(r['item']) for r in map(json.loads, (src / 'inputs.jsonl').open())}
        srows = [json.loads(l) for p in sorted((src / 'results').glob('group?-measurements.jsonl')) for l in p.open()]
        for variant, spec in run['variants'].items():
            config = json.loads((out / 'workers' / (variant + '.json')).read_text())
            files = _COMMON + EXEC_FILES[spec['backend']]
            if any(srun['source_hashes'].get(f) != digest(ROOT / f) for f in files):
                continue
            same = [v for v in srun['variants'] if (src / 'workers' / (v + '.json')).exists()
                    and json.loads((src / 'workers' / (v + '.json')).read_text()) == config]
            n = 0
            for r in srows:
                k = (r['key'], r['turn'])
                if r['variant'] not in same or (variant,) + k in taken or k not in mine or theirs.get(k) != mine[k]:
                    continue
                taken.add((variant,) + k)
                rows.append(dict(r, variant=variant, reused_from=dict(run=str(src.relative_to(ROOT)), variant=r['variant'],
                                                                       gpu_pair=srun['gpu_pairs'][r['lane']])))
                n += 1
            if n:
                record.append(dict(run=str(src.relative_to(ROOT)), variant=variant, source_variants=same, rows=n, checked_files=files))
    with (out / 'results' / 'reused-measurements.jsonl').open('x') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    return record, sorted(taken)


def lane(path, index):
    out = Path(path)
    run = json.loads((out / 'run.json').read_text())
    tasks = {t['key']: t for t in json.loads((out / 'tasks.json').read_text())}
    pairs = run['gpu_pairs']
    mine = [i for i in run['items'] if run['task_order'].index(i['key']) % len(pairs) == index]
    wanted = {(i['key'], i['turn']) for i in mine}
    lines = {}
    for line in (out / 'inputs.jsonl').open():
        rec = json.loads(line)
        if (rec['key'], rec['turn']) in wanted:
            lines[(rec['key'], rec['turn'])] = rec['item']
    pair, prefix = pairs[index], run['logs']['launcher'].removesuffix('.launcher.log')
    reused = {tuple(x) for x in run.get('reused_rows', [])}
    counts, code, error = Counter(), 1, None
    try:
        with (out / 'results' / f'group{index}-measurements.jsonl').open('x') as rows, \
             (out / 'results' / f'group{index}-failures.jsonl').open('x') as failures:
            for variant in run['variant_orders'][index]:
                method, label, worker, lost = run['variants'][variant]['method'], f'group{index}-{variant}', None, None
                restarts = 0

                def start(number):
                    """Start (or restart) the worker; restart logs and traces get their own suffix, nothing is overwritten."""
                    suffix = '' if number == 0 else f'.restart{number}'
                    python = run['variants'][variant].get('python', 'envs/qwen-msd/bin/python')
                    w = StreamWorkerClient(python=python, config=out / 'workers' / (variant + '.json'),
                        gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT, request_timeout=run['budget']['request_timeout'],
                        shutdown_timeout=60, log_path=prefix + '.' + label + suffix + '.worker.log',
                        output_path=out / 'results' / (label + suffix + '.jsonl'))
                    w.__enter__()
                    for k, warm in enumerate(run['warmups']):
                        warm = deepcopy(warm)
                        warm['request_id'] = f'{run["run_tag"]}:{label}{suffix}:warmup{k}'
                        w.send(warm)
                    return w

                try:
                    worker = start(0)
                except Exception as exc:
                    traceback.print_exc()
                    lost = 'worker start failed: ' + str(exc)[:500]
                for i in mine:
                    if (variant, i['key'], i['turn']) in reused:
                        continue
                    if lost is not None:
                        failures.write(json.dumps(dict(variant=variant, key=i['key'], turn=i['turn'], kind='skipped', message=lost)) + '\n')
                        counts['failed'] += 1
                        continue
                    item, task = lines[(i['key'], i['turn'])], tasks[i['key']]
                    request = item['conditions']['full_history']
                    write(out / 'results' / f'group{index}-live.json', dict(at=now(), variant=variant, key=i['key'],
                                                                           turn=i['turn'], completed=counts['completed']))
                    row = None
                    while row is None:
                        try:
                            record = worker.send(request)
                            row = measurement(record, item, 'full_history', method, task, index, label)
                        except Exception as exc:
                            traceback.print_exc()
                            # A CUDA fault poisons the worker's context and every later request; restart it instead.
                            broken = isinstance(exc, WorkerError) and (not isinstance(exc, WorkerResponseError) or 'CUDA error' in str(exc))
                            retry = broken and restarts < MAX_RESTARTS
                            failures.write(json.dumps(dict(variant=variant, key=i['key'], turn=i['turn'], kind='request',
                                                           retried=retry, message=f'{type(exc).__name__}: {exc}'[:2000])) + '\n')
                            failures.flush()
                            if broken:
                                worker.close(graceful=False)
                                worker = None
                                if retry:
                                    restarts += 1
                                    try:
                                        worker = start(restarts)
                                        continue
                                    except Exception as start_exc:
                                        traceback.print_exc()
                                        exc = start_exc
                                lost = 'worker lost: ' + str(exc)[:500]
                            counts['failed'] += 1
                            break
                    if row is None:
                        continue
                    row.update(key=i['key'], benchmark=i['benchmark'], variant=variant, phase=i['phase'])
                    rows.write(json.dumps(row) + '\n')
                    rows.flush()
                    counts['completed'] += 1
                if worker is not None:
                    worker.close(graceful=lost is None)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'results' / f'group{index}-exit.json', dict(exit_code=code, error=error, finished_at=now(), **counts))
    if code:
        raise SystemExit(code)


def ratio(num, den):
    return num / den if den else float('nan')


def finalize(out, run):
    variants = list(run['variants'])
    files = sorted((out / 'results').glob('group?-measurements.jsonl')) + sorted((out / 'results').glob('reused-measurements.jsonl'))
    rows = [json.loads(line) for p in files for line in p.open()]
    failures = [json.loads(line) for p in sorted((out / 'results').glob('group?-failures.jsonl')) for line in p.open()]
    by = defaultdict(dict)
    for r in rows:
        by[(r['key'], r['turn'])][r['variant']] = r
    ref = run.get('reference', 'hivis')  # baseline drafter of this variant set
    refs = run.get('references', {})  # per-variant baseline drafter where a set holds several drafters
    # Whole-trajectory runs weight each sampled turn by the turns it stands for; other runs weight every turn 1.
    weight = {(i['key'], i['turn']): i.get('weight', 1.0) for i in run['items']}
    lossless = {v: dict(compared=0, identical=0) for v in variants if v != 'ar'}
    for cells in by.values():
        if 'ar' in cells:
            for v, r in cells.items():
                if v != 'ar':
                    lossless[v]['compared'] += 1
                    lossless[v]['identical'] += r['output_token_ids'] == cells['ar']['output_token_ids'] and r['stop_reason'] == cells['ar']['stop_reason']
    metrics = {}
    for bench in sorted({r['benchmark'] for r in rows}):
        # Acceptance needs every drafter variant; speedup additionally needs the AR baseline of the same turn.
        complete = [k for k, cells in by.items() if k[0].startswith(bench + '/') and all(v in cells for v in variants if v != 'ar')]
        timed = [k for k in complete if 'ar' in by[k]]
        for v in variants:
            if v == 'ar' or not complete:
                continue
            base = refs.get(v, ref)
            w = {k: weight[k] for k in complete}
            sel = [by[k][v] for k in complete]
            tasks = defaultdict(lambda: [0, 0, 0, 0])
            for k in complete:
                t = tasks[k[0]]
                t[0] += w[k] * by[k][v]['accepted_committed']; t[1] += w[k] * by[k][v]['verification_cycle_count']
                t[2] += w[k] * by[k][base]['accepted_committed']; t[3] += w[k] * by[k][base]['verification_cycle_count']
            rel = [ratio(a, b) / ratio(c, d) - 1 for a, b, c, d in tasks.values() if b and d and c]
            metrics[f'{bench}/{v}'] = dict(turns=len(sel), tasks=len(tasks),
                accepted_length=ratio(math.fsum(w[k] * by[k][v]['accepted_committed'] for k in complete),
                                      math.fsum(w[k] * by[k][v]['verification_cycle_count'] for k in complete)),
                decode_speedup=ratio(math.fsum(w[k] * by[k]['ar']['decode_seconds'] for k in timed),
                                     math.fsum(w[k] * by[k][v]['decode_seconds'] for k in timed)) if timed else None,
                speedup_turns=len(timed),
                draft_seconds_per_cycle=ratio(math.fsum(w[k] * by[k][v]['draft_seconds'] for k in complete),
                                              math.fsum(w[k] * by[k][v]['verification_cycle_count'] for k in complete)),
                **{f'mean_task_change_vs_{base}': sum(rel) / len(rel) if rel else None,
                   f'tasks_improved_vs_{base}': sum(x > 0 for x in rel)},
                mean_input_tokens=ratio(sum(r['input_tokens'] for r in sel), len(sel)),
                weighted=any(i.get('weight') is not None for i in run['items']))
    final = [f for f in failures if not f.get('retried')]  # retried requests succeeded or failed again on a fresh worker
    result = dict(completed=len(rows), reused=sum('reused_from' in r for r in rows), planned=len(run['items']) * len(variants), failures=len(final),
                  worker_restarts=len(failures) - len(final),
                  lossless=lossless, metrics=metrics)
    write(out / 'results/comparison.json', result, exclusive=True)
    return result


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    children, code, error, result = [], 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        ctx = multiprocessing.get_context('spawn')
        for index in range(len(run['gpu_pairs'])):
            p = ctx.Process(target=lane, args=(str(out), index)); p.start(); children.append(p)
        while any(c.is_alive() for c in children):
            time.sleep(10)
        result = finalize(out, run)
        ok = result['failures'] == 0 and result['completed'] == result['planned'] and \
            all(v['identical'] == v['compared'] for v in result['lossless'].values())
        code = 0 if ok and all(c.exitcode == 0 for c in children) else 1
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        for c in children:
            if c.is_alive():
                c.terminate()
        write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
            check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error,
            lane_exit_codes=[c.exitcode for c in children], **result, raw_results=str(out / 'results')))
    return code


def prepare(run_type, variant_set, n_tasks, offsets, max_pairs, rectifier=None, pair_indices=None, sources=None, phase='late', reuse=(),
            samples=TRAJECTORY_SAMPLES, q25_games=False, visual_rectifier=None, msd_visual_rectifier=None, caps=None):
    base = json.loads((BALROG_RUN / 'run.json').read_text())
    usage = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    busy = {u for u, m in (l.split(', ') for l in usage.strip().splitlines()) if int(m) > 500}
    candidates = base['gpu_pairs'] if pair_indices is None else [base['gpu_pairs'][i] for i in pair_indices]
    pairs = [p for p in candidates if not set(p) & busy][:max_pairs]  # user limit: at most 4 GPUs in total
    if not pairs:
        raise RuntimeError('No free GPU pair')
    variants = variant_sets(offsets, rectifier, visual_rectifier, msd_visual_rectifier)[variant_set]
    if variant_set in ('return-check', 'main-return', 'main-return-table', 'qwen3vl-main-return') and visual_rectifier is None:
        raise ValueError('--visual-rectifier is required for the ReTurn variant sets')
    if variant_set in ('main-return', 'main-return-table', 'msd-return-check') and msd_visual_rectifier is None:
        raise ValueError('--msd-visual-rectifier is required for the MSD ReTurn variants')
    if variant_set in ('rectifier', 'final', 'msd', 'msd-main', 'main', 'main-crop', 'main-return', 'main-return-table', 'qwen3vl-method', 'qwen3vl-mnn-method', 'qwen3vl-mnn-main') and rectifier is None:
        raise ValueError('--rectifier is required for the rectifier variant set')
    out, run = archive(run_type, f'method-screen-{variant_set}', 'profile')
    directory(out / 'workers', '# workers\n\nOne worker config per variant: experiment-two AR/HiViS settings plus the variant options.')
    directory(out / 'results', '# results\n\nRaw worker traces, per-response measurements, failures and the comparison summary.')
    calibration_tasks, offset_files = [], [offsets] if offsets else []
    if rectifier and not offsets:
        import torch
        saved = torch.load(rectifier, map_location='cpu')
        runs = saved['calibration']  # its training pairs: one run or a list of runs
        if isinstance(runs, str) and runs.startswith('['):  # train_rectifier.py stores a merged list as its str()
            import ast
            runs = ast.literal_eval(runs)
        runs = (runs if isinstance(runs, list) else [runs]) + list(saved.get('adaptation_calibration', []))  # adapted benchmarks too
        offset_files = [Path(c) / 'results' / 'offsets.pt' for c in runs]
        # A Qwen3-VL rectifier works on the drafter's fc output, which differs between EAGLE-3 heads: refuse a mismatch.
        drafts = {json.loads((ROOT / c / 'run.json').read_text()).get('worker_config', {}).get('draft_path') for c in runs}
        for variant, (_, backend, extra) in variants.items():
            if backend == QWEN3VL and 'draft_feature_rectifier' in extra:
                wanted = extra.get('draft_path', QWEN3VL_WORKER['draft_path'])
                if drafts != {wanted}:
                    raise ValueError(f'{variant}: rectifier calibrated with drafter {sorted(map(str, drafts))}, variant uses {wanted}')
    if offset_files:
        import torch
        calibration_tasks = sorted({task for f in offset_files for _, task, _, _ in torch.load(f, map_location='cpu')['per_request']})
    vcr_files = [f for f in (visual_rectifier, msd_visual_rectifier) if f]
    vcr_tasks = set()  # training and selection tasks of the visual rectifiers
    if vcr_files:
        import torch
        for f in vcr_files:
            saved = torch.load(f, map_location='cpu')
            vcr_tasks |= {t.split('/', 1)[1] for t in list(saved['train_tasks']) + list(saved['val_tasks'])}
    # Formal runs skip the screening tasks (first SCREEN_TASKS of each benchmark), the calibration tasks and the visual
    # rectifier tasks. Skipping the latter (earlier runs refused them) leaves the first 24 tasks unchanged: none of them was one.
    skip = SCREEN_TASKS if run_type == 'formal' else 0
    exclude = sorted(set(calibration_tasks) | vcr_tasks) if run_type == 'formal' else ()
    caps = caps or {}
    if phase == 'early' and not sources:
        raise ValueError('--phase early needs --inputs rollout manifests')
    if q25_games and not sources:
        raise ValueError('--q25-games adds the Qwen2.5-VL BALROG and Sokoban trajectories to --inputs')
    greedy = dict(turns_of=(lambda n: trajectory_turns(n, samples)), phase=phase) if phase == 'trajectory' else {}
    tasks, items = [], []
    if q25_games or not sources:
        tasks, items = freeze_greedy(out, {b: min(n_tasks, caps.get(b, n_tasks)) for b in ('balrog', 'sokoban')},
                                     skip=skip, exclude=exclude, **greedy)
    if sources:
        if tasks:
            (out / 'tasks.json').unlink()  # rewritten below with the tasks of both sources
        tasks, more = freeze_sources(out, sources, n_tasks, skip=skip, exclude=exclude, phase=phase, samples=samples,
                                     prior_tasks=tasks if tasks else None, caps=caps)
        items = items + more
    if offset_files:
        overlap = sorted({t['task_id'] for t in tasks} & set(calibration_tasks))
        if overlap and run_type == 'formal':
            raise ValueError(f'Evaluation tasks overlap the offset calibration tasks: {overlap}')
        # smoke/debug only check code paths and screening behaviour; an overlap is recorded, never reported as a result
        run['calibration_overlap_tasks'] = overlap
    if vcr_files:  # their training and selection tasks must not be evaluation tasks of a formal run
        overlap = sorted({t['task_id'] for t in tasks} & vcr_tasks)
        if overlap and run_type == 'formal':
            raise ValueError(f'Evaluation tasks overlap the visual rectifier training/selection tasks: {overlap}')
        run['visual_rectifier_overlap_tasks'] = overlap
    for variant, (method, backend, extra) in variants.items():
        if backend in (QWEN3VL, QWEN3VL_RETURN):
            config = dict(QWEN3VL_WORKER, backend=backend, method=method)
        elif backend in (AGENT_MSD, MSD_CROP, MSD_RETURN):
            draft = MSD_DRAFT
            config = dict({k: v for k, v in base['workers']['hivis'].items() if k != 'visual_probe_interval'},
                          **draft, backend=backend, method=method)
        else:
            config = dict(base['workers'][method], cross_turn_cache=False, backend=backend)
        write(out / 'workers' / (variant + '.json'), dict(config, **extra), exclusive=True)
    reference = 'hivis' if 'hivis' in variants else ('msd' if 'msd' in variants else next(v for v in variants if v != 'ar'))  # baseline drafter of the set
    # MSD variants are compared with original MSD when the set also holds HiViS
    references = {v: 'msd' for v, (_, b, _) in variants.items() if b in (AGENT_MSD, MSD_CROP, MSD_RETURN) and 'msd' in variants and reference != 'msd'}
    paths = [Path(__file__), ROOT / 'scripts/method/runs.py', ROOT / 'scripts/method/run_context_policy.py',
             ROOT / 'scripts/multimodal_transfer/stage2_history.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]
    order = list(variants)
    import hashlib
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    diff = subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT)
    untracked = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard'], cwd=ROOT, text=True).split()
    run['code_version'] = dict(commit=head, dirty=bool(diff or untracked), diff_sha256=hashlib.sha256(diff).hexdigest(),
                               untracked=untracked, note='Exact source of every used file is pinned by source_hashes.')
    target = 'Qwen3-VL-8B with EAGLE-3' if variant_set.startswith('qwen3vl') else \
        ('MSD on Qwen2.5-VL-7B' if variant_set in ('msd', 'msd-main') else
         'MSD on Qwen2.5-VL-7B' if variant_set in ('msd-compact-check', 'msd-return-check') else
         'HiViS and MSD on Qwen2.5-VL-7B' if variant_set in ('main', 'main-baselines', 'main-crop', 'main-crop-context', 'crop-check', 'return-check', 'main-return', 'main-return-table') else 'HiViS on Qwen2.5-VL-7B')
    run['phase'] = phase
    if variant_set in DECISIONS:
        run['decision_rule'] = DECISIONS[variant_set]
    if phase == 'trajectory':
        run['trajectory_sampling'] = dict(samples=samples, rule='midpoints of equal strata of turns 0..T-1; each sampled turn weighs T/samples',
                                          metrics='accepted length and decode speedup are weighted sums over sampled turns, i.e. estimates of whole-trajectory totals')
    if references:
        run['references'] = references
    run.update(purpose=f'Method screening ({variant_set} variants, {len(tasks)} tasks, {phase} turns): drafter variants for '
               f'{target}; target unchanged, outputs must equal AR.', reference=reference,
               question='Which drafter-side components raise acceptance on long multimodal-agent histories, and do they combine?',
               offsets=str(offsets) if offsets else None, calibration_offsets=[str(f) for f in offset_files],
               rectifier=str(rectifier) if rectifier else None, visual_rectifier=str(visual_rectifier) if visual_rectifier else None,
               msd_visual_rectifier=str(msd_visual_rectifier) if msd_visual_rectifier else None,
               input_sources=dict({k: ', '.join(str(p) for b, p in (sources or []) if b == k) for k, _ in (sources or [])},
                                  **({'balrog, sokoban': 'Qwen2.5-VL BALROG and Sokoban trajectories'} if q25_games else {}))
                             or 'Qwen2.5-VL BALROG and Sokoban trajectories',
               calibration_tasks=calibration_tasks, calibration_overlap=('checked: none' if not run.get('calibration_overlap_tasks') else 'smoke/debug only: see calibration_overlap_tasks') if offset_files else None,
               inputs=str(out / 'inputs.jsonl'), warmups=base['warmups'], gpu_pairs=pairs,
               task_order=[t['key'] for t in tasks], items=items,
               variant_orders=[order[i % len(order):] + order[:i % len(order)] for i in range(len(pairs))],
               variants={k: dict(method=m, backend=b, **x, **({'python': PYTHON[b]} if b in PYTHON else {}))
                         for k, (m, b, x) in variants.items()},
               budget=dict(gpu_count=2 * len(pairs), request_timeout=1800, wall_clock_limit=None, retries=MAX_RESTARTS,
                           responses=len(items) * len(variants)),
               failure_policy=f'A failed request is recorded and skipped; after a CUDA fault or a lost worker the worker is restarted and the request retried (at most {MAX_RESTARTS} restarts per variant and lane), after that the rest of that variant on the lane is skipped.',
               acceptance='All planned responses measured; every speculative variant output identical to AR on the same request.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
               input_hashes={str(out / 'inputs.jsonl'): digest(out / 'inputs.jsonl'),
                             **{str(f): digest(f) for f in offset_files},
                             **({str(rectifier): digest(rectifier)} if rectifier else {}),
                             **{str(f): digest(f) for f in vcr_files},
                             **{str(v): digest(Path(v)) for _, v in (sources or [])}})
    if caps:
        run['first_source_caps'] = caps
    if reuse:
        if any(json.loads((Path(s) / 'run.json').read_text())['run_type'] != run_type for s in reuse):
            raise ValueError('Rows are reused only from runs of the same run type')
        run['reuse'], run['reused_rows'] = find_reusable(out, run, reuse)
        run['budget']['responses_to_run'] = run['budget']['responses'] - len(run['reused_rows'])
    seal(out, run, [str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'],
                          responses=run['budget']['responses'], to_run=run['budget'].get('responses_to_run', run['budget']['responses']),
                          gpu_pairs=len(pairs), tasks=len(tasks))))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug', 'formal'], default='debug')
    parser.add_argument('--variants', choices=['offset', 'rectifier', 'final', 'msd', 'qwen3vl', 'qwen3vl-method', 'qwen3vl-diag', 'qwen3vl-context', 'qwen3vl-drafters', 'msd-main', 'main', 'main-baselines', 'main-crop', 'main-crop-context', 'crop-check', 'qwen3vl-crop-check', 'qwen3vl-mnn-method', 'qwen3vl-mnn-main', 'return-check', 'main-return', 'msd-compact-check', 'qwen3vl-compact-check', 'msd-return-check', 'qwen3vl-main-return', 'main-return-table'], default='offset')
    parser.add_argument('--tasks', type=int, default=12)
    parser.add_argument('--offsets', type=Path)
    parser.add_argument('--rectifier', type=Path)
    parser.add_argument('--visual-rectifier', type=Path, help='visual-rectifier.pt of train_visual_rectifier.py (ReTurn variant sets)')
    parser.add_argument('--msd-visual-rectifier', type=Path, help='visual-rectifier.pt trained for the MSD drafter (MSD ReTurn variants)')
    parser.add_argument('--pair-indices', help='comma-separated indices into the base GPU pairs (0: GPUs 0-1, 1: 2-3, ...), to avoid racing other launches')
    parser.add_argument('--max-pairs', type=int, default=2, help='GPU pairs to use; the user allows at most 4 GPUs in total')
    parser.add_argument('--inputs', action='append', default=[], metavar='BENCH=PATH',
                        help='frozen inputs instead of the Qwen2.5-VL trajectories: a rollout manifest.json '
                             '(balrog, crafter, sokoban, osworld) or gui-odyssey=evaluation.jsonl; repeat per benchmark')
    parser.add_argument('--phase', choices=['late', 'early', 'trajectory'], default='late',
                        help='turns to measure: late, early (rollout manifests only) or trajectory (a systematic sample of every trajectory)')
    parser.add_argument('--samples', type=int, default=TRAJECTORY_SAMPLES, help='sampled turns per trajectory for --phase trajectory')
    parser.add_argument('--q25-games', action='store_true', help='also measure the Qwen2.5-VL BALROG and Sokoban trajectories next to --inputs')
    parser.add_argument('--reuse', action='append', default=[], type=Path, metavar='RUN_DIR',
                        help='copy rows this run would reproduce exactly from an earlier run of the same type (same request, '
                             'worker config and execution code; the GPU pair may differ); repeatable')
    parser.add_argument('--cap', action='append', default=[], metavar='BENCH=N',
                        help='take at most N tasks from the first source of BENCH (the rest of --tasks come from its later --inputs)')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        raise SystemExit(prepare(args.run_type, args.variants, args.tasks, args.offsets, args.max_pairs, args.rectifier,
                                 None if args.pair_indices is None else [int(x) for x in args.pair_indices.split(',')],
                                 [tuple(x.split('=', 1)) for x in args.inputs], args.phase, args.reuse, args.samples, args.q25_games,
                                 args.visual_rectifier, args.msd_visual_rectifier,
                                 {b: int(n) for b, n in (x.split('=', 1) for x in args.cap)}))
    raise SystemExit(execute(args.run_dir))
