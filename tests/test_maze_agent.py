"""Strict maze protocol and history/leakage regression checks (CPU only)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sdbench.maze_agent import ACTIONS, ENV_ACTIONS, parse_action, observation_message, run_episode


def answer(action):
    return 'Explanation: Observation: Blue circle. Progress: Still navigating. Decision: Take this step. <|FINAL|>'+action+'<|END|>'


class MazeProtocolTests(unittest.TestCase):
    def test_strict_single_direction_and_marker_boundary(self):
        for action in ACTIONS:self.assertEqual(parse_action(answer(action)),action)
        for bad in ['right left','move 0','RIGHT',"('move', 0)",'stop\nright']:
            with self.assertRaises(ValueError):parse_action(answer(bad))
        for bad in [answer('right')+' extra',answer('right')+answer('up'),'<|FINAL|>right<|END|>']:
            with self.assertRaises(ValueError):parse_action(bad)
        self.assertEqual([ENV_ACTIONS[a] for a in ACTIONS],["('move', 0)","('move', 1)","('move', 2)","('move', 3)","('stop', 'stop')"])

    def test_public_observation_contains_only_image_feedback_and_rules(self):
        m=observation_message(Path('/frozen.png'),'Cannot move into a wall.')
        self.assertEqual([x['type'] for x in m['content']],['text','image','text'])
        self.assertIn('Cannot move into a wall.',m['content'][-1]['text'])
        for key in ['maze_map','agent_location','shortest','reward']:self.assertNotIn(key,json.dumps(m))

    def test_reaching_target_requires_explicit_stop_and_full_history(self):
        import numpy as np
        class FakeEnv:
            def __init__(self):self.n=0
            def get_init_state(self):return dict(agent_location=[0,self.n],maze_map=[[0,0]],target_location=[0,1])
            def step(self,a):
                if a==ENV_ACTIONS['right']:
                    self.n=1;return np.ones((32,32,3),dtype=np.uint8),0.,False,False,dict(env_feedback='Action executed successfully.')
                assert a==ENV_ACTIONS['stop']
                return np.ones((32,32,3),dtype=np.uint8),1.,True,False,dict(env_feedback='Action executed successfully.')
            def close(self):pass
        env=FakeEnv();seen=[]
        def infer(q):
            seen.append(q)
            return dict(response=dict(output_text=answer('right' if len(seen)==1 else 'stop'),stop_reason='eos',output_token_ids=[1,2]))
        with tempfile.TemporaryDirectory() as tmp, patch('sdbench.maze_agent.open_environment',return_value=(env,np.zeros((32,32,3),dtype=np.uint8),{})):
            result=run_episode(dict(task_id='unit',episode_seed=1),infer,Path(tmp)/'episode')
            self.assertTrue(result['summary']['success']);self.assertEqual(result['summary']['model_turns'],2)
            self.assertEqual([m['role'] for m in seen[1]['messages']],['system','user','assistant','user'])
            self.assertEqual(seen[1]['messages'][:2],seen[0]['messages'])
            self.assertEqual(seen[1]['messages'][2]['content'],answer('right'))
            self.assertNotIn('maze_map',json.dumps(seen));self.assertEqual(result['summary']['moved_steps'],1)


if __name__=='__main__':unittest.main()
