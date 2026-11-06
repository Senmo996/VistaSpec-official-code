"""Resume selection and relaxed output checks retain strict input/config identity."""
from copy import deepcopy
import unittest
from scripts.multimodal_transfer.resume_sokoban import measurement_index,missing_turns,retained_comparison,restoration_requests

class ResumeTests(unittest.TestCase):
    def test_incremental_restoration_preserves_original_prompts(self):
        qs=[dict(request_id=f't/{i}',turn_id=i,cache_namespace='original',generation=dict(max_new_tokens=8192),messages=['history',i]) for i in range(4)]
        before=deepcopy(qs);restores=list(restoration_requests(qs,3,100))
        self.assertEqual([q['turn_id'] for q in restores],[0,1,2])
        self.assertEqual([q['cache_control'] for q in restores],['reset','reuse','reuse'])
        self.assertEqual(qs,before)
        for i,q in enumerate(restores):
            self.assertEqual(q['messages'],qs[i]['messages']);self.assertEqual(q['generation']['max_new_tokens'],2)
            self.assertEqual(q['cache_namespace'],'original');self.assertNotEqual(q['request_id'],qs[i]['request_id'])
    def test_partial_matrix_replays_only_missing_method_turns(self):
        qs=[dict(request_id=f'task/{i}',turn_id=i) for i in range(4)]
        records=[dict(request_id=q['request_id'],method='ar') for q in qs]
        records += [dict(request_id=qs[i]['request_id'],method='hivis') for i in [0,1,3]]
        idx=measurement_index(records)
        self.assertEqual(missing_turns(qs,'ar',idx),[])
        self.assertEqual(missing_turns(qs,'hivis',idx),[2])
        with self.assertRaises(ValueError):measurement_index(records+[records[0]])
        with self.assertRaises(ValueError):missing_turns([qs[0],qs[2]],'ar',idx)
    def test_output_and_stop_differences_are_retained(self):
        r=dict(request_id='q',method='ar',request_fingerprint='input',comparison_fingerprint='config',lane=2,condition='full_history',output_token_ids=[1,2],output_tokens=2,stop_reason='eos')
        c=deepcopy(r);c.update(method='hivis',output_token_ids=[1,3,4],output_tokens=3,stop_reason='length')
        check=retained_comparison(r,c)
        self.assertFalse(check['matched']);self.assertFalse(check['tokens_match']);self.assertFalse(check['stop_match']);self.assertEqual(check['first_token_difference'],1)
        self.assertEqual(c['output_token_ids'],[1,3,4])
        for key,value in [('request_fingerprint','changed'),('comparison_fingerprint','changed'),('lane',0)]:
            altered=deepcopy(c);altered[key]=value
            with self.assertRaises(ValueError):retained_comparison(r,altered)

if __name__=='__main__':unittest.main()
