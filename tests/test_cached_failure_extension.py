"""Failure cohort selection must be distinct and independent of finish/performance order."""
import unittest
from scripts.multimodal_transfer.extend_cached_failures import select_extra


class FailureExtensionSelection(unittest.TestCase):
    def fixtures(self):
        old = [dict(task_id='old', game='g', seed=0)]
        candidates = [dict(rank=i, task_id='t' + str(i), game='g', seed=i) for i in range(6)]
        outcomes = {str(i): dict(episode='unused') for i in reversed(range(6))}
        summaries = {str(i): dict(task_id='t' + str(i), run_type='formal', success=False,
                                 model_turns=64, termination='environment_limit') for i in range(6)}
        return old, candidates, outcomes, summaries

    def test_rank_order_excludes_alias_success_short_and_runtime_failure(self):
        old, candidates, outcomes, summaries = self.fixtures()
        summaries['1']['success'] = True
        summaries['2']['model_turns'] = 10
        summaries['3']['termination'] = 'infrastructure_error'
        chosen, eligible = select_extra(old, list(reversed(candidates)), outcomes, summaries, target=2)
        self.assertEqual([s['rank'] for s in chosen], [4, 5])
        self.assertEqual(chosen, eligible)

    def test_missing_required_failures_cannot_reduce_target(self):
        old, candidates, outcomes, summaries = self.fixtures()
        with self.assertRaises(ValueError):
            select_extra(old, candidates, outcomes, summaries, target=6)

    def test_smoke_source_is_not_formal_evidence(self):
        old, candidates, outcomes, summaries = self.fixtures()
        summaries['1']['run_type'] = 'smoke'
        with self.assertRaises(ValueError):
            select_extra(old, candidates, outcomes, summaries, target=2)


if __name__ == '__main__':
    unittest.main()
