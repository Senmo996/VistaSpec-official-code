"""Exercise Qwen's allocator when an idle pair becomes available mid-benchmark."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.common.alfworld_runs import write
from scripts.method import qwen35_main as main


class ShardTests(unittest.TestCase):
    def test_idle_pairs_take_remaining_requests_once(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            job, parent, smoke, resources = [root/name for name in ('sokoban', 'queue', 'smoke', 'weights')]
            for path in (job, parent):
                (path/'results').mkdir(parents=True)
            gemma = root/'20261115-dev-gemma-own-main-osworld-finished'
            gemma.mkdir()
            queries = [dict(turn=i) for i in range(3)]
            write(job/'run.json', dict(benchmark='sokoban', budget=dict(requests=len(queries))))
            write(job/'results/requests.json', queries)
            write(job/'results/data.json', dict(requests=len(queries)))
            run = dict(jobs={'sokoban':str(job)}, smoke=str(smoke), resources=str(resources),
                       budget=dict(gpu_pool=list(range(6))), logs=dict(wait=str(parent/'wait.log')))
            assignments, tick = [], 0

            def advance(_):
                nonlocal tick
                tick += 1
                self.assertLess(tick, 6)

            def idle_devices(_):
                if tick < 2:
                    return {2, 3, 4, 5}
                return set()

            def plan(dest, frozen, offset, pair, table, python, script):
                self.assertEqual((dest, frozen), (job, queries))
                shard = root/f'shard-{offset}'
                assignments.append((tick, offset, pair, shard))
                return shard, dict(budget=dict(requests=1))

            def status(path):
                if path == job:
                    return tick >= 4
                return tick >= 3

            devices = {g:dict(memory=0, uuid=str(g)) for g in range(6)}
            with patch.object(main, 'FORMAL', root), patch.object(main, 'terminal', return_value=True), \
                    patch.object(main, 'worker_state', side_effect=status), \
                    patch.object(main, 'gpu_table', return_value=devices), \
                    patch.object(main, 'active_project_gpus', side_effect=idle_devices), \
                    patch.object(main.runs, 'launch'), patch.object(main.qwen35_shards, 'prepare_shard', side_effect=plan), \
                    patch.object(main.time, 'sleep', side_effect=advance):
                main.coordinate(parent, run)
            self.assertEqual([(t, i, p) for t, i, p, _ in assignments],
                             [(1, 0, (0, 1)), (2, 1, (2, 3)), (2, 2, (4, 5))])
            result = main.read(job/'results/measurement-shards.json')
            self.assertEqual(result['assigned'], 3)
            self.assertEqual(result['shards'], {str(i):str(dest) for _, i, _, dest in assignments})
