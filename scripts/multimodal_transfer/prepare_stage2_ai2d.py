#!/usr/bin/env python3
"""Freeze AI2D test100 with publisher hashes; reuse independent ScienceQA validation8."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.prepare_stage2_scienceqa import download
from sdbench.multimodal_stage2 import scienceqa_message, OUTPUT_INSTRUCTION

REPO = 'lmms-lab-encoder/ai2d'
REVISION = 'c83a9b9692933aff8349157c88a413df9d02c4e5'
FILES = [dict(path='data/test-00000-of-00002.parquet', size=62292686,
              sha256='450ecfa95b0c475ba214cd9a33b7ec5d1d782e7321a54fc652453d8776743702'),
         dict(path='data/test-00001-of-00002.parquet', size=77173738,
              sha256='13f5813136e51902cc4048bf48c53104b29dbe7ac7d31b170c0e9c36bceed06b')]
VALIDATION = ROOT / 'outputs/data/scienceqa/stage2-f18b0a70359e-12a88e'


def read(path):
    return json.loads(Path(path).read_text())


def execute(out):
    run = read(out/'run.json'); data=Path(run['data_dir'])
    code,error,manifest=1,None,None
    try:
        for path,sha in run['source_hashes'].items():
            if digest(ROOT/path)!=sha: raise ValueError('Preparation source changed')
        for path,sha in run['input_hashes'].items():
            if digest(path)!=sha: raise ValueError('Independent development inputs changed')
        with ThreadPoolExecutor(max_workers=2) as pool:
            paths=list(pool.map(lambda item:download(item,data/'raw',Path(run['tmp_dir']),REPO,REVISION),FILES))
        import pyarrow.parquet as pq
        from PIL import Image
        rows=[]
        for path in paths:rows.extend(pq.read_table(path).to_pylist())
        if len(rows)!=3088: raise ValueError('Pinned AI2D test row count differs')
        selected=sorted(random.Random(1234).sample(range(len(rows)),100))
        prompt_rows,scores,identities=[],[],[]
        for index in selected:
            row=rows[index];task_id=f'ai2d-test-{index:04d}'
            choices=row['options'];answer=int(row['answer'])
            if len(choices)!=4 or not 0<=answer<4:raise ValueError('Invalid four-choice source')
            blob=row['image']['bytes']
            if not blob:raise ValueError('Missing embedded image')
            path=data/'test-images'/f'{index:04d}.png'
            with Image.open(io.BytesIO(blob)) as picture:picture.convert('RGB').save(path)
            message,labels=scienceqa_message(dict(question=row['question'],choices=choices),image_path=str(path))
            prompt_rows.append(dict(task_id=task_id,row_id=index,split='test',benchmark='ai2d-test-stage2',
                allowed_values=labels,messages=[dict(role='system',content=OUTPUT_INSTRUCTION),message]))
            scores.append(dict(task_id=task_id,row_id=index,answer=labels[answer]))
            identities.append(dict(task_id=task_id,row_id=index,source_image_path=row['image'].get('path'),
                source_image_sha256=hashlib.sha256(blob).hexdigest(),image_sha256=digest(path),
                source_shard=str(paths[0 if index<pq.ParquetFile(paths[0]).metadata.num_rows else 1]),
                row_question_sha256=hashlib.sha256(row['question'].encode()).hexdigest()))
        validation=read(VALIDATION/'validation-inputs.json')
        old_scores={r['official_id']:r['answer'] for r in read(VALIDATION/'validation-scoring.json')}
        dev_scores=[];dev_images={}
        for row in validation:
            row['benchmark']='scienceqa-validation-stage2'
            dev_scores.append(dict(task_id=row['task_id'],answer=old_scores[row['official_id']]))
            for msg in row['messages']:
                if isinstance(msg['content'],list):
                    for block in msg['content']:
                        if block['type']=='image':dev_images[block['path']]=digest(block['path'])
        if set(dev_images.values())&{r['image_sha256'] for r in identities}:
            raise ValueError('Development/test images overlap')
        for name,value in [('test-inputs',prompt_rows),('test-scoring',scores),('test-identity',identities),
                           ('validation-inputs',validation),('validation-scoring',dev_scores)]:
            write(data/(name+'.json'),value,exclusive=True)
        manifest=dict(dataset='AI2D',packaging_repo=REPO,revision=REVISION,publisher_files=FILES,
            row_count=3088,selected_rows=selected,seed=1234,question_count=100,
            unique_selected_images=len({r['image_sha256'] for r in identities}),
            sampling='Concatenate pinned parquet shards in filename order; Random(1234).sample100 rows, then sort. No answer or model-outcome selection.',
            development_source=str(VALIDATION),development_count=8,
            development_policy='Existing independent ScienceQA validation images qualify the unchanged science-image MCQ interface. No AI2D test task is used for smoke or tuning.',
            provenance='AI2D test split as packaged by lmms-lab-encoder; global row IDs scoped to pinned revision, not claimed to be original author question IDs.',
            files={str(p):digest(p) for p in data.rglob('*') if p.is_file() and p.name!='README.md'},
            external_validation_images=dev_images)
        write(data/'manifest.json',manifest,exclusive=True)
        write(out/'results/data-receipt.json',manifest,exclusive=True)
        code=0
    except Exception as exc:
        error=dict(type=type(exc).__name__,message=re.sub(r'https?://[^\s]+','<redacted-url>',str(exc)))
        print(json.dumps(error),flush=True)
    write(out/'summary.json',dict(run_tag=out.name,run_type='smoke',state='completed' if code==0 else 'failed',
        check_passed=code==0,exit_code=code,finished_at=now(),logs=run['logs'],error=error,data_dir=str(data),
        benchmark='ai2d',test_count=100 if code==0 else 0,validation_count=8 if code==0 else 0,
        model_calls=0,manifest=str(data/'manifest.json') if manifest else None,
        development_policy='ScienceQA validation8, separated from AI2D test100; no test-based tuning.'))
    return code


def prepare(start=True):
    out,run=archive('smoke','ai2d-test100-data-freeze','data')
    directory(out/'results','# AI2D data audit\n\nData receipt records source revision, publisher hashes, selected row IDs and independent development inputs. No model results or subdirectories.')
    parent=directory(ROOT/'outputs/data/ai2d','# AI2D\n\nEach version directory freezes publisher parquet files, sampled test images, public prompts and separate scoring labels. Development inputs reference existing ScienceQA validation images. Add new immutable preparations as version directories.')
    data=parent/out.name
    directory(data,'# AI2D test100\n\n[Raw sources](raw/README.md) are unchanged pinned parquet shards. [Test images](test-images/README.md) contain RGB conversions. manifest.json and test-identity.json track provenance; *-inputs.json contains public prompts, *-scoring.json contains private labels. Validation images are referenced from ../../scienceqa/stage2-f18b0a70359e-12a88e/.')
    directory(data/'raw','# Publisher parquet files\n\nTwo test shards fixed to a Hugging Face commit and LFS SHA256. Retained unchanged. No subdirectories.')
    directory(data/'test-images','# Test images\n\n100 PNG files named by global row index in the pinned shard sequence. RGB conversion preserves pixel dimensions; the model processor controls resizing. No subdirectories.')
    append_once(parent/'README.md',f'- [{out.name}]({out.name}/README.md): Fixed test100, seed1234; independent development interface checks.')
    append_once(parent.parent/'README.md','- [ai2d/](ai2d/README.md): Versioned AI2D science-diagram multiple-choice inputs, source shards and scoring separation.')
    run.update(purpose='Freeze100 AI2D single-image multiple-choice test questions and audit publisher hashes, prompts and separate scoring labels.',
        data_dir=str(data),repo=REPO,revision=REVISION,publisher_files=FILES,
        source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'scripts/multimodal_transfer/prepare_stage2_scienceqa.py',ROOT/'sdbench/multimodal_stage2.py']},
        input_hashes={str(VALIDATION/n):digest(VALIDATION/n) for n in ['validation-inputs.json','validation-scoring.json','manifest.json']},
        budget=dict(gpu_count=0,model_calls=0,test_questions=100,development_questions=8,download_bytes=sum(f['size'] for f in FILES),download_attempts=3),seed=1234)
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',__file__,'execute','--run-dir',out])
    if not start:return out
    launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute']);p.add_argument('--run-dir',type=Path)
    a=p.parse_args();raise SystemExit(prepare() if a.action=='prepare' else execute(a.run_dir))
