"""Statistics must be reproducible from committed tokens and measured durations."""
import importlib
import unittest

from test_contracts import cycle


class MetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.api = importlib.import_module("sdbench.metrics")
        except ModuleNotFoundError:
            cls.api = None

    def setUp(self):
        self.assertIsNotNone(self.api, "sdbench.metrics must implement trace statistics")

    def test_verified_and_committed_acceptance_have_explicit_denominators(self):
        trace = [
            cycle(),
            cycle(cycle_index=1, proposed_token_ids=[5, 9, 7],
                  accepted_token_ids=[5, 9, 7], correction_token_id=None,
                  bonus_token_id=8, committed_token_ids=[5, 9]),
        ]
        summary = self.api.summarize_cycles(trace)
        self.assertEqual(summary["proposal_count"], 6)
        self.assertEqual(summary["accepted_verified"], 5)
        self.assertEqual(summary["accepted_committed"], 4)
        self.assertEqual(summary["committed_token_count"], 5)
        self.assertEqual(summary["acceptance_rate"], 4 / 6)
        self.assertEqual(summary["verified_acceptance_rate"], 5 / 6)
        self.assertEqual(summary["mean_accepted_length"], 2)
        self.assertEqual(summary["mean_committed_length"], 2.5)
        self.assertAlmostEqual(summary["total_seconds"], 0.8)
        self.assertAlmostEqual(summary["draft_seconds"], 0.2)
        self.assertAlmostEqual(summary["verify_seconds"], 0.4)

    def test_ar_has_no_acceptance_rate_or_acceptance_length(self):
        ar = cycle(proposed_token_ids=[], accepted_token_ids=[],
                   correction_token_id=4, committed_token_ids=[4], proposal_count=0,
                   draft_seconds=None)
        summary = self.api.summarize_cycles([ar])
        self.assertIsNone(summary["acceptance_rate"])
        self.assertIsNone(summary["verified_acceptance_rate"])
        self.assertIsNone(summary["mean_accepted_length"])
        self.assertEqual(summary["mean_committed_length"], 1)
        self.assertEqual(summary["verification_cycle_count"], 0)

    def test_tree_utilization_uses_all_nodes_but_acceptance_uses_selected_path(self):
        summary = self.api.summarize_cycles([cycle(
            proposal_kind="tree", proposal_count=7, root_token_id=5,
            committed_token_ids=[5, 1],
        )])
        self.assertEqual(summary["proposal_count"], 7)
        self.assertEqual(summary["proposed_path_token_count"], 3)
        self.assertEqual(summary["acceptance_rate"], 1 / 3)
        self.assertEqual(summary["verified_acceptance_rate"], 2 / 3)
        self.assertEqual(summary["tree_node_utilization"], 1 / 7)
        self.assertEqual(summary["verified_tree_node_utilization"], 2 / 7)
        self.assertEqual(summary["committed_token_count"], 2)

    def test_empty_trace_does_not_invent_time_or_acceptance(self):
        summary = self.api.summarize_cycles([])
        self.assertEqual(summary["cycle_count"], 0)
        self.assertEqual(summary["committed_token_count"], 0)
        for field in ("acceptance_rate", "mean_accepted_length", "mean_committed_length",
                      "draft_seconds", "verify_seconds", "total_seconds"):
            self.assertIsNone(summary[field], field)

    def test_partial_timings_do_not_turn_missing_time_into_zero(self):
        summary = self.api.summarize_cycles([
            cycle(), cycle(cycle_index=1, draft_seconds=None, total_seconds=None)])
        self.assertIsNone(summary["draft_seconds"])
        self.assertIsNone(summary["total_seconds"])
        self.assertAlmostEqual(summary["verify_seconds"], 0.4)
        self.assertEqual(summary["timing_observations"]["total_seconds"], 1)

    def test_duplicate_or_gapped_cycle_indices_are_rejected(self):
        for bad in (0, 2):
            with self.subTest(index=bad), self.assertRaises(ValueError):
                self.api.summarize_cycles([cycle(), cycle(cycle_index=bad)])

    def test_finite_individual_times_cannot_produce_nonfinite_summary(self):
        from sdbench.contracts import ContractError
        for field in ("draft_seconds", "verify_seconds", "total_seconds"):
            with self.subTest(field=field), self.assertRaises(ContractError):
                self.api.summarize_cycles([
                    cycle(**{field: 1e308}),
                    cycle(cycle_index=1, **{field: 1e308}),
                ])

    def test_large_integer_time_sum_raises_contract_error(self):
        from sdbench.contracts import ContractError
        with self.assertRaises(ContractError):
            self.api.summarize_cycles([
                cycle(total_seconds=10 ** 308),
                cycle(cycle_index=1, total_seconds=10 ** 308),
                cycle(cycle_index=2, total_seconds=0.1),
            ])

    def test_timing_sum_is_accurate_across_python_versions(self):
        trace = [cycle(cycle_index=i, total_seconds=value)
                 for i, value in enumerate([1e16, 1.0, 1.0])]
        self.assertEqual(self.api.summarize_cycles(trace)["total_seconds"], 10000000000000002.0)


if __name__ == "__main__":
    unittest.main()
