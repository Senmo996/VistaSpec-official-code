"""CPU check: the decoding-time rectifier delta equals the trained network (sdbench/backends/agent_rectifier.py)."""
import math
import unittest

import torch

from scripts.method.train_rectifier import Rectifier
from sdbench.backends.agent_rectifier import AgentRectifierBackend


class RectifierMatchesTrainingTest(unittest.TestCase):
    def test_delta_matches_network(self):
        torch.manual_seed(0)
        hidden, rank = 32, 4
        net = Rectifier.build(hidden, rank)
        with torch.no_grad():
            for p in net.parameters():
                p.normal_()
        state = net.state_dict()
        backend = AgentRectifierBackend.__new__(AgentRectifierBackend)
        backend.torch = torch
        backend._rectifier = dict(down=state['down.weight'], up=state['up.weight'], scale=state['scale'], bias=state['bias'],
                                  benchmarks=['balrog', 'sokoban'], scope='generated', gain=1.0)
        h = torch.randn(1, 5, hidden)
        for index, images in ((0, 7), (1, 30)):
            backend._context = (index, images)
            got = backend._delta(h)
            want = net(h[0], torch.full((5,), float(images)), torch.full((5,), index, dtype=torch.long))[None]
            self.assertTrue(torch.allclose(got, want, atol=1e-5), (index, images))
        self.assertAlmostEqual(math.log1p(30), float(torch.log1p(torch.tensor(30.0))), places=5)


if __name__ == '__main__':
    unittest.main()
