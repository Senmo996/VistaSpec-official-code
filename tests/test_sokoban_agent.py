"""Sokoban action, hidden-input and full-history/termination contracts."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from sdbench.sokoban_agent import ACTIONS, ENV_ACTIONS, parse_action, observation_message, run_episode

def answer(action):return 'Explanation: I can push the visible box toward its target by moving '+action+'. <|FINAL|>'+action+'<|END|>'

class SokobanProtocolTests(unittest.TestCase):
    def test_action_boundary(self):
        self.assertEqual([ENV_ACTIONS[a] for a in ACTIONS],[1,2,3,4])
        for a in ACTIONS:self.assertEqual(parse_action(answer(a)),a)
        for a in ['up, down','stop','Up',"('move', 0)",'left\nright']:
            with self.assertRaises(ValueError):parse_action(answer(a))
        for a in [answer('up')+' extra','<|FINAL|>up<|END|>',answer('up')*2]:
            with self.assertRaises(ValueError):parse_action(a)
    def test_public_input(self):
        q=observation_message(Path('/image.png'),'The action was blocked.',0)
        for key in ['room_fixed','room_state','agent_location','shortest_solution']:self.assertNotIn(key,json.dumps(q))
        self.assertIn('no previous action',q['content'][-1]['text'])
    def test_push_completion_and_history(self):
        import numpy as np
        class Fake:
            n=0
            def get_init_state(self):return dict(agent_location=[0,self.n],room_state=[[self.n]])
            def step(self,a):
                self.n+=1;done=self.n==2
                return np.full((96,96,3),self.n,dtype=np.uint8),10.9 if done else -.1,done,False,{
                    'env_feedback':'The box was pushed.' if done else 'You moved one cell.',
                    'action.moved_box':done,'all_boxes_on_target':done}
            def close(self):pass
        seen=[]
        def infer(q):
            seen.append(q);return dict(response=dict(output_text=answer('right'),stop_reason='eos',output_token_ids=[1,2,3]))
        with tempfile.TemporaryDirectory() as tmp,patch('sdbench.sokoban_agent.open_environment',return_value=(Fake(),np.zeros((96,96,3),dtype=np.uint8),{})):
            result=run_episode(dict(task_id='unit'),infer,Path(tmp)/'episode')
            self.assertTrue(result['summary']['success']);self.assertEqual(result['summary']['box_pushes'],1)
            self.assertEqual([m['role'] for m in seen[1]['messages']],['system','user','assistant','user'])
            self.assertEqual(seen[1]['messages'][:2],seen[0]['messages']);self.assertNotIn('room_state',json.dumps(seen))
            from PIL import Image
            p=Path(seen[0]['messages'][-1]['content'][1]['path'])
            with Image.open(p) as image:self.assertEqual(image.size,(384,384))
            with Image.open(p.with_suffix('.raw.png')) as image:self.assertEqual(image.size,(96,96))

if __name__=='__main__':unittest.main()
