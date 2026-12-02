"""Exercise OSWorld scheduling against frozen evidence without allocating CUDA devices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.method import gemma_batch_queue as batch


class BatchQueueChecks(unittest.TestCase):
    def test_candidate_selection_preserves_source_order_even_with_short_trajectories(self):
        candidates = [{'task_id': str(i)} for i in range(5)]
        tasks = [dict(q, eligible=i!=1) for i,q in enumerate(candidates)]
        lanes = [tasks[::2], tasks[1::2]]
        self.assertEqual(batch.ordered_wave(candidates, lanes), tasks)
        for bad in ([tasks[:2],tasks[3:]], [tasks,tasks[:1]]):
            with self.assertRaises(ValueError):
                batch.ordered_wave(candidates, bad)

    def test_real_rows_survive_late_pair_release_and_out_of_order_shards(self):
        ref = batch.ROOT/'outputs/experiments/formal/agent-sd-method/20261115-153747-gemma-own-main-balrog-517533'
        qs = batch.formal.read(ref/'results/requests.json')[:3*batch.BLOCK]
        count = len(qs)*len(batch.formal.METHODS)
        with (ref/'results/measurements.jsonl').open() as stream:
            rows = [json.loads(next(stream)) for _ in range(count)]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/'osworld'
            (out/'results').mkdir(parents=True)
            batch.write(out/'results/requests.json',qs)
            batch.write(out/'results/data.json',{'requests':len(qs)})
            parent=Path(tmp)/'parent'
            parent.mkdir()
            owners=[]
            for pair in batch.PAIRS:
                sibling=Path(tmp)/str(pair[0])
                sibling.mkdir()
                batch.write(sibling/'run.json',dict(gpu_indices=pair))
                owners.append(str(sibling))
            batch.write(out/'run.json',dict(gpu_indices=batch.PAIRS[0]))
            batch.write(parent/'run.json',dict(jobs={'formal':owners+[str(out)]}))
            run=dict(parent=str(parent),gpu_indices=batch.PAIRS[0],methods=list(batch.formal.METHODS),
                     wanted_tasks=15,trajectory_samples=8,run_type='smoke')
            tick=0
            launches=[]
            def fake_start(parent, kind, label, action, pair, requests, global_offset):
                self.assertEqual(requests,qs[global_offset:global_offset+batch.BLOCK])
                path=Path(tmp)/label
                (path/'results').mkdir(parents=True)
                batch.write(path/'run.json',dict(gpu_indices=pair,gpu_uuids=['fixture-'+str(g) for g in pair]))
                batch.write(path/'results/requests.json',requests)
                lane_rows=rows[global_offset*5:(global_offset+len(requests))*5]
                (path/'results/measurements.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in lane_rows))
                launches.append((global_offset,tuple(pair),tick,path))
                return path
            def fake_status(path):
                if str(path) in owners:
                    return True if tick>=1 else None
                return True if tick>=3 or path != launches[0][-1] and tick>=2 else None
            def advance(_):
                nonlocal tick
                tick+=1
                self.assertLess(tick,10)
            with patch.object(batch.formal,'gpu_table',return_value={g:{'memory':0} for g in range(6)}), \
                 patch.object(batch.formal,'active_project_gpus',side_effect=lambda _: {0,1} if tick<2 else set()), \
                 patch.object(batch,'terminal',side_effect=fake_status), patch.object(batch,'start_job',side_effect=fake_start), \
                 patch.object(batch.time,'sleep',side_effect=advance):
                result=batch.distribution(out,run)
            self.assertEqual([(offset,gpus,t) for offset,gpus,t,p in launches],
                             [(0,(2,3),0),(40,(4,5),1),(80,(0,1),2)])
            self.assertEqual(result['main_table']['metrics'],batch.formal.summarize_records(qs,rows))
            self.assertEqual(result['actual_measurements'],count)
            for broken in (rows[1:], [rows[1],rows[0],*rows[2:]]):
                with self.assertRaises(ValueError):
                    batch.merge_blocks(qs,[(qs,broken,{})],batch.formal.METHODS)


if __name__=='__main__':
    unittest.main()
