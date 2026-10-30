#!/usr/bin/env python3
"""Freeze Gemma-success-first BALROG seeds without reusing any model answers."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch

SOURCE = ROOT / 'outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3'


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, candidates, excluded, checks = 1, None, [], [], []
    manifest = Path(run['data_dir']) / 'manifest.json'
    try:
        from sdbench.balrog_games import open_game
        from sdbench.balrog_formal import observation_signature as gemma_signature
        from sdbench.stage2_balrog import GAMES, observation_signature
        from scripts.multimodal_transfer.screen_stage2_balrog import selected_prefix
        for path, sha in run['input_hashes'].items():
            if digest(path) != sha:
                raise ValueError('Frozen source input changed: ' + path)
        for path, sha in run['source_hashes'].items():
            if digest(ROOT / path) != sha:
                raise ValueError('Frozen preparation code changed: ' + path)
        selection = json.loads(Path(run['gemma_selection']).read_text())
        if selection['run_type'] != 'formal' or not selection['selection_frozen'] or len(selection['selected']) != 100:
            raise ValueError('Expected 100 frozen formal Gemma successes')
        seen_keys, seen_signatures = set(), set()
        source_receipts = []
        def initial(game, seed):
            env, observation, metadata = open_game(game, seed=seed)
            try:
                return gemma_signature(observation), observation_signature(observation), metadata['max_steps']
            finally:
                env.close()
        for index, item in enumerate(selection['selected']):
            sample = item['sample']
            key = (sample['game'], sample['seed'])
            if sample['game'] not in GAMES or sample['seed'] in {42,43,44,4242} or key in seen_keys:
                raise ValueError('Invalid or repeated priority seed')
            if set(item['methods']) != {'ar','eagle3','dflash'}:
                raise ValueError('Missing Gemma verification method')
            evidence = {}
            for method, ref in item['methods'].items():
                if digest(ref['path']) != ref['sha256']:
                    raise ValueError('Gemma summary hash changed')
                summary = json.loads(Path(ref['path']).read_text())
                if not summary['success'] or summary['termination'] != 'environment_terminated':
                    raise ValueError('Source is not an all-method success')
                evidence[method] = dict(path=ref['path'], sha256=ref['sha256'])
            old_sig, new_sig, env_steps = initial(*key)
            if old_sig != sample['initial_signature'] or new_sig in seen_signatures:
                raise ValueError('Gemma seed initial observation changed or is duplicated: ' + sample['task_id'])
            candidates.append(dict(rank=index, task_id='balrog2-gemma-' + sample['task_id'],
                game=key[0], seed=key[1], initial_signature=new_sig,
                source_group='gemma_all_methods_success', gemma_task_id=sample['task_id'],
                gemma_selection_index=index, gemma_initial_signature=old_sig,
                source_evidence=evidence, current_environment_max_steps=env_steps))
            source_receipts.append(dict(task_id=sample['task_id'], initial_matches=True, methods=evidence))
            seen_keys.add(key); seen_signatures.add(new_sig)
        checks.append('100 prior tasks have all three successful formal summaries with matching hashes and identical current initial observations')
        for rank in range(300):
            if len(candidates) == 300:
                break
            game, seed = GAMES[rank % 5], 20261028 + rank // 5
            if (game,seed) in seen_keys:
                excluded.append(dict(original_rank=rank,game=game,seed=seed,reason='duplicate_game_seed'))
                continue
            _, signature, env_steps = initial(game,seed)
            if signature in seen_signatures:
                excluded.append(dict(original_rank=rank,game=game,seed=seed,reason='duplicate_initial_observation'))
                continue
            candidates.append(dict(rank=len(candidates), task_id=f'balrog2-{rank:03d}-{game}-{seed}',
                game=game,seed=seed,initial_signature=signature,source_group='original_new_candidate',
                original_candidate_rank=rank,current_environment_max_steps=env_steps))
            seen_keys.add((game,seed));seen_signatures.add(signature)
        if len(candidates) < 100 or len(candidates) > 300:
            raise ValueError('Candidate budget violated')
        assert len({x['initial_signature'] for x in candidates}) == len(candidates)
        assert [x['rank'] for x in candidates] == list(range(len(candidates)))
        checks.append('Bounded unique seeds and initial observations; original fallback order retained; no speed-based reordering')
        outcomes = {str(i): {'success':True} for i in range(1,101)}
        assert selected_prefix(outcomes,100) is None
        outcomes['0'] = {'success':True}
        assert selected_prefix(outcomes,100) == list(range(100))
        checks.append('Rank-prefix stop still waits for earlier work and freezes exactly the first 100 successes')
        policy = ('First the existing 100 Gemma all-method-success tasks in their frozen selection order; '
                  'then original Qwen candidates in frozen order, excluding duplicate game/seed or initial observation. '
                  'At most 300 evaluated candidates. Every success is newly evaluated with Qwen/HiViS; '
                  'Gemma outputs are never included in prompts. Stop at the first 100 current successes by candidate rank.')
        write(manifest, dict(version='gemma-success-priority-v1',source_gemma_run=str(SOURCE),
            gemma_selection=run['gemma_selection'],gemma_selection_sha256=digest(run['gemma_selection']),
            policy=policy,priority_count=100,candidate_count=len(candidates),candidates=candidates,
            excluded=excluded,created_at=now(),preparation_run=str(out)),exclusive=True)
        write(out/'results/source-verification.json',source_receipts,exclusive=True)
        write(out/'results/checks.json',checks,exclusive=True)
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='smoke',state='completed' if code==0 else 'failed',
        check_passed=code==0,exit_code=code,finished_at=now(),logs=run['logs'],error=error,
        candidate_manifest=str(manifest) if code==0 else None,candidates=len(candidates),priority_count=min(100,len(candidates)),
        excluded=len(excluded),priority_games=dict(Counter(x['game'] for x in candidates[:100])),
        total_games=dict(Counter(x['game'] for x in candidates)),checks=checks,gpu_calls=0,model_calls=0,
        caveat='This changes selection conditioning, not Qwen success labels, prompts, model parameters or model budget.'))
    return code


def prepare():
    out,run=archive('smoke','gemma-success-priority-candidates','data')
    directory(out/'results','# Candidate verification\n\nPrior formal-summary hashes, current environment identity checks and rank-prefix selection checks. No model inference.')
    parent=directory(ROOT/'outputs/data/balrog','# BALROG derived data\n\nVersioned reusable task manifests. Each child documents its model-independent seeds, provenance and selection policy.')
    data=directory(parent/out.name,'# Gemma-priority BALROG candidates\n\n[manifest.json](manifest.json) orders 100 previously verified Gemma successes before deduplicated new candidates. Only seeds, game IDs and provenance are reused; no prior answers enter current model prompts.')
    append_once(parent/'README.md',f'- [{out.name}]({out.name}/README.md): Gemma-success-first candidates for current Qwen/HiViS screening.')
    source_files=[SOURCE/'results/selection/balrog.json',SOURCE/'completion-verification.json',SOURCE/'summary.json']
    scripts=[Path(__file__),ROOT/'scripts/multimodal_transfer/screen_stage2_balrog.py',ROOT/'sdbench/balrog_games.py',
             ROOT/'sdbench/balrog_formal.py',ROOT/'sdbench/stage2_balrog.py',ROOT/'configs/balrog-easy-games.json']
    run.update(purpose='Freeze the user-requested Gemma-success-first candidate queue; recheck 100 source successes and initial observations, then deduplicate fallback seeds within 300 model candidates',
        gemma_selection=str(source_files[0]),source_gemma_run=str(SOURCE),data_dir=str(data),
        input_hashes={str(p):digest(p) for p in source_files},source_hashes={str(p.relative_to(ROOT)):digest(p) for p in scripts},
        budget=dict(gpu_calls=0,model_calls=0,max_environment_initializations=400,max_model_candidates=300),
        acceptance='100 source successes verified, same initial environments, unique bounded manifest, stable rank cutoff')
    seal(out,run,[ROOT/'envs/balrog-games/bin/python','-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute']);p.add_argument('--run-dir',type=Path)
    a=p.parse_args();raise SystemExit(prepare() if a.action=='prepare' else execute(a.run_dir))
