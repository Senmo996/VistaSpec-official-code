"""Safety checks for immutable-prefix continuation and physical-pair provenance."""
from copy import deepcopy
import unittest
from scripts.image_ablation.rebalance_remaining import allocate, compare_cross_pair, index_rows


class RebalanceChecks(unittest.TestCase):
    def job(self,i,cost=1,forced=None):
        return dict(task={'rank':i},item={'turn':i},conditions=['with_image','text_only'],predicted_seconds=cost,forced_pair=forced)

    def test_all_units_once_and_conditions_together(self):
        jobs=[self.job(i,i+1) for i in range(20)]
        lanes,costs=allocate(jobs,[['a','b'],['c','d'],['e','f'],['g','h']])
        self.assertEqual(sorted(j['task']['rank'] for lane in lanes for j in lane),list(range(20)))
        self.assertTrue(all(len(j['conditions'])==2 for lane in lanes for j in lane))
        self.assertEqual(sum(costs),210)
        self.assertLessEqual(max(costs)-min(costs),20)

    def test_partial_turn_is_pinned_to_its_original_pair(self):
        job=self.job(0,100,['c','d']);job['conditions']=['text_only']
        lanes,_=allocate([job,self.job(1)], [['a','b'],['c','d']])
        self.assertIn(job,lanes[1]);self.assertNotIn(job,lanes[0])

    def test_unknown_forced_pair_rejected(self):
        with self.assertRaises(ValueError):allocate([self.job(0,forced=['x','y'])],[['a','b']])

    def test_duplicate_cells_rejected_but_methods_remain_distinct(self):
        a={'request_id':'x','method':'ar'};b={'request_id':'x','method':'eagle3'}
        self.assertEqual(len(index_rows([a,b])),2)
        with self.assertRaises(ValueError):index_rows([a,a])

    def rows(self):
        a=dict(request_id='x',request_fingerprint='f',comparison_fingerprint='c',lane=2,condition='text_only',
            method='ar',output_token_ids=[1,2,3],output_tokens=3,stop_reason='eos',physical_gpu_pair=['a','b'])
        b=deepcopy(a);b.update(lane=0,method='eagle3',physical_gpu_pair=['c','d'])
        return a,b

    def test_cross_pair_is_explicit_without_relaxing_input_checks(self):
        a,b=self.rows();c=compare_cross_pair(a,b)
        self.assertTrue(c['matched']);self.assertFalse(c['same_physical_pair'])
        self.assertEqual(c['reference_gpu_pair'],['a','b'])
        b['comparison_fingerprint']='different'
        self.assertFalse(compare_cross_pair(a,b)['matched'])

    def test_token_and_stop_mismatches_remain_failures(self):
        a,b=self.rows();b['output_token_ids'][1]=9
        self.assertFalse(compare_cross_pair(a,b)['matched'])
        a,b=self.rows();b['stop_reason']='length'
        self.assertFalse(compare_cross_pair(a,b)['matched'])


if __name__=='__main__':unittest.main()
