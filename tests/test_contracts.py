"""CPU-only behavioral tests for the interchange contract."""
import copy
import importlib
import unittest


def request():
    return {
        "request_id": "r1", "benchmark": "fixture", "task_id": "t1", "turn_id": 0,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe."},
            {"type": "image", "path": "fixtures/image.png"},
        ]}],
        "generation": {"max_new_tokens": 4, "temperature": 0.0,
                       "repetition_penalty": 1.0, "eos_token_ids": [9]},
    }


def cycle(**updates):
    value = {
        "cycle_index": 0, "proposed_token_ids": [1, 2, 3],
        "accepted_token_ids": [1, 2], "correction_token_id": 8,
        "bonus_token_id": None, "committed_token_ids": [1, 2, 8],
        "proposal_count": 3,
        "draft_seconds": 0.1, "verify_seconds": 0.2, "total_seconds": 0.4,
    }
    value.update(updates)
    return value


def response(**updates):
    value = {
        "request_id": "r1", "backend": "fixture", "model": "target@revision",
        "method": "ar", "output_token_ids": [1, 2, 3, 4], "output_text": "text",
        "stop_reason": "length", "status": "ok",
        "timings": {"total_seconds": None}, "metrics": {},
    }
    value.update(updates)
    return value


def target_cycle(index, token):
    return cycle(
        cycle_index=index, proposed_token_ids=[], accepted_token_ids=[],
        correction_token_id=None, root_token_id=token,
        committed_token_ids=[token], proposal_count=0)


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.api = importlib.import_module("sdbench.contracts")
        except ModuleNotFoundError:
            cls.api = None

    def setUp(self):
        self.assertIsNotNone(self.api, "sdbench.contracts must implement the public protocol")

    def test_request_accepts_local_image_blocks_and_does_not_mutate(self):
        raw = request()
        original = copy.deepcopy(raw)
        validated = self.api.validate_request(raw)
        self.assertEqual(validated["messages"], raw["messages"])
        self.assertEqual(validated["generation"]["suppress_tokens"], [])
        self.assertEqual(raw, original)
        validated["messages"][0]["content"][0]["text"] = "changed"
        self.assertEqual(raw, original)

    def test_greedy_generation_rejects_unsupported_or_invalid_settings(self):
        for field, value in [
            ("temperature", 0.1), ("temperature", False),
            ("repetition_penalty", 0.9), ("max_new_tokens", True),
            ("max_new_tokens", -1), ("suppress_tokens", [True]),
        ]:
            with self.subTest(field=field, value=value):
                raw = request()
                raw["generation"][field] = value
                with self.assertRaises(ValueError):
                    self.api.validate_request(raw)

    def test_request_rejects_unknown_generation_options(self):
        raw = request()
        raw["generation"]["do_sample"] = True
        with self.assertRaises(ValueError):
            self.api.validate_request(raw)

    def test_non_string_enums_raise_contract_error(self):
        for bad in ([], {}, 0, False, None):
            with self.subTest(field="role", bad=bad):
                raw = request()
                raw["messages"][0]["role"] = bad
                with self.assertRaises(self.api.ContractError):
                    self.api.validate_request(raw)
            with self.subTest(field="proposal_kind", bad=bad):
                with self.assertRaises(self.api.ContractError):
                    self.api.validate_cycle(cycle(proposal_kind=bad))
            for field in ("status", "stop_reason"):
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises(self.api.ContractError):
                        self.api.validate_response(response(**{field: bad}))

    def test_request_rejects_backend_model_method_inside_request(self):
        for name in ("backend", "model", "method"):
            with self.subTest(name=name):
                raw = request()
                raw[name] = "worker-owned"
                with self.assertRaises(ValueError):
                    self.api.validate_request(raw)

    def test_eos_tail_accepts_verified_but_uncommitted_tokens(self):
        validated = self.api.validate_cycle(cycle(
            proposed_token_ids=[1, 9, 3], accepted_token_ids=[1, 9, 3],
            correction_token_id=None, bonus_token_id=4,
            committed_token_ids=[1, 9],
        ))
        self.assertEqual(validated["accepted_verified"], 3)
        self.assertEqual(validated["accepted_committed"], 2)

    def test_length_cap_can_drop_bonus_without_counting_it_as_accepted(self):
        validated = self.api.validate_cycle(cycle(
            accepted_token_ids=[1, 2, 3], correction_token_id=None,
            bonus_token_id=4, committed_token_ids=[1, 2, 3],
        ))
        self.assertEqual(validated["accepted_committed"], 3)

    def test_bonus_is_not_an_accepted_proposal(self):
        validated = self.api.validate_cycle(cycle(
            accepted_token_ids=[1, 2, 3], correction_token_id=None,
            bonus_token_id=4, committed_token_ids=[1, 2, 3, 4],
        ))
        self.assertEqual(validated["accepted_committed"], 3)

    def test_tree_root_precedes_selected_path_and_is_not_accepted(self):
        validated = self.api.validate_cycle(cycle(
            proposal_kind="tree", proposal_count=7, root_token_id=5,
            committed_token_ids=[5, 1, 2, 8],
            tree_token_ids=[1, 2, 3, 4, 6, 7, 8],
            retrieve_indices=[[0, 1, 2], [0, 3, 4]],
        ))
        self.assertEqual(validated["accepted_verified"], 2)
        self.assertEqual(validated["accepted_committed"], 2)

    def test_root_eos_or_root_at_budget_leaves_no_committed_acceptances(self):
        validated = self.api.validate_cycle(cycle(
            root_token_id=9, proposal_kind="tree", proposal_count=7,
            committed_token_ids=[9],
        ))
        self.assertEqual(validated["accepted_verified"], 2)
        self.assertEqual(validated["accepted_committed"], 0)

    def test_tree_proposal_count_cannot_be_less_than_selected_path(self):
        with self.assertRaises(ValueError):
            self.api.validate_cycle(cycle(proposal_kind="tree", proposal_count=2))

    def test_bad_cycle_counts_and_prefixes_are_rejected(self):
        invalid = [
            {"proposal_count": 2}, {"accepted_token_ids": [1, 3]},
            {"accepted_verified": 3}, {"accepted_committed": 4},
            {"committed_token_ids": [1, 2, 7]},
            {"bonus_token_id": 6}, {"correction_token_id": None, "bonus_token_id": 6},
            {"draft_seconds": float("nan")}, {"verify_seconds": -1},
            {"cycle_index": True},
        ]
        for updates in invalid:
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.api.validate_cycle(cycle(**updates))

    def test_greedy_correction_cannot_equal_first_rejected_proposal(self):
        with self.assertRaises(self.api.ContractError):
            self.api.validate_cycle(cycle(correction_token_id=3, committed_token_ids=[1, 2, 3]))

    def test_missing_times_remain_explicitly_unknown(self):
        raw = cycle()
        del raw["draft_seconds"]
        self.assertIsNone(self.api.validate_cycle(raw)["draft_seconds"])

    def test_response_validates_eos_and_rejects_tokens_after_eos(self):
        raw = response(output_token_ids=[1, 9], stop_reason="eos")
        self.api.validate_response(raw, request=request())
        for ids, reason in [([1, 9, 3], "eos"), ([1], "eos"), ([1, 9], "length")]:
            with self.subTest(ids=ids, reason=reason), self.assertRaises(ValueError):
                self.api.validate_response(
                    response(output_token_ids=ids, stop_reason=reason), request=request())

    def test_length_response_must_reach_the_cap(self):
        self.api.validate_response(response(), request=request())
        for ids in ([1], [1, 2, 3, 4, 5]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.api.validate_response(response(output_token_ids=ids), request=request())

    def test_successful_response_cannot_emit_suppressed_tokens(self):
        raw = request()
        raw["generation"]["suppress_tokens"] = [2]
        with self.assertRaises(ValueError):
            self.api.validate_response(response(), request=raw)

    def test_embedded_request_cannot_disagree_with_explicit_request(self):
        embedded = request()
        embedded["messages"][0]["content"][0]["text"] = "Different"
        with self.assertRaises(ValueError):
            self.api.validate_response(response(request=embedded), request=request())

    def test_embedded_request_uses_strict_nested_json_types(self):
        explicit, embedded = request(), request()
        explicit["extension"] = {"options": [False]}
        embedded["extension"] = {"options": [0]}
        with self.assertRaises(self.api.ContractError):
            self.api.validate_response(response(request=embedded), request=explicit)

    def test_public_metric_counts_reject_boolean_or_float_without_trace(self):
        counts = ("cycle_count", "verification_cycle_count", "proposal_count",
                  "proposed_path_token_count", "accepted_verified", "accepted_committed",
                  "committed_token_count", "tree_proposal_count")
        for field in counts:
            for bad in (True, 1.0, -1):
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises(self.api.ContractError):
                        self.api.validate_response(response(metrics={field: bad}))
        with self.assertRaises(self.api.ContractError):
            self.api.validate_response(response(metrics={
                "timing_observations": {"total_seconds": True}}))

    def test_trace_metric_equality_does_not_treat_boolean_as_one(self):
        raw = response(output_token_ids=[1, 2, 8], metrics={"cycle_count": True})
        with self.assertRaises(self.api.ContractError):
            self.api.validate_response(raw, cycles=[cycle()])
        raw["metrics"] = {"timing_observations": {
            "draft_seconds": True, "verify_seconds": 1, "total_seconds": 1}}
        with self.assertRaises(self.api.ContractError):
            self.api.validate_response(raw, cycles=[cycle()])

    def test_unrepresentable_timing_raises_contract_error(self):
        huge = 10 ** 400
        with self.assertRaises(self.api.ContractError):
            self.api.validate_cycle(cycle(total_seconds=huge))
        with self.assertRaises(self.api.ContractError):
            self.api.validate_response(response(timings={"total_seconds": huge}))

    def test_zero_budget_empty_response_is_valid(self):
        raw = request()
        raw["generation"]["max_new_tokens"] = 0
        self.api.validate_response(response(output_token_ids=[], output_text=""), request=raw)

    def test_error_response_requires_explicit_failure(self):
        error = response(status="error", stop_reason="error", error="backend failed",
                         output_token_ids=[], output_text="")
        self.api.validate_response(error, request=request())
        for updates in [{"status": "ok"}, {"error": ""}, {"stop_reason": "length"}]:
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.api.validate_response(dict(error, **updates), request=request())

    def test_response_trace_must_reproduce_output_and_metrics(self):
        trace = [cycle(committed_token_ids=[1, 2, 8])]
        raw = response(output_token_ids=[1, 2, 8], metrics={"accepted_committed": 2})
        self.api.validate_response(raw, cycles=trace)
        with self.assertRaises(ValueError):
            self.api.validate_response(response(), cycles=trace)
        raw["metrics"]["accepted_committed"] = 3
        with self.assertRaises(ValueError):
            self.api.validate_response(raw, cycles=trace)

    def test_nonterminal_cycle_cannot_discard_accepted_tokens(self):
        trace = [cycle(
            accepted_token_ids=[1, 2, 3], correction_token_id=None, bonus_token_id=4,
            committed_token_ids=[1]),
            target_cycle(1, 8), target_cycle(2, 7), target_cycle(3, 6)]
        for eos in ([9], None):
            with self.subTest(eos=eos):
                raw_request = request()
                raw_request["generation"]["eos_token_ids"] = eos
                with self.assertRaises(self.api.ContractError):
                    self.api.validate_response(
                        response(output_token_ids=[1, 8, 7, 6]), request=raw_request, cycles=trace)

    def test_nonterminal_cycle_cannot_discard_root(self):
        trace = [cycle(
            root_token_id=5, accepted_token_ids=[1, 2, 3], correction_token_id=None,
            committed_token_ids=[]),
            target_cycle(1, 8), target_cycle(2, 7), target_cycle(3, 6), target_cycle(4, 4)]
        with self.assertRaises(self.api.ContractError):
            self.api.validate_response(
                response(output_token_ids=[8, 7, 6, 4]), request=request(), cycles=trace)

    def test_terminal_budget_can_clip_root_and_accepted_prefix(self):
        raw_request = request()
        raw_request["generation"]["max_new_tokens"] = 2
        trace = [cycle(
            root_token_id=5, accepted_token_ids=[1, 2, 3], correction_token_id=None,
            bonus_token_id=4, committed_token_ids=[5, 1])]
        self.api.validate_response(
            response(output_token_ids=[5, 1]), request=raw_request, cycles=trace)

    def test_terminal_eos_can_clip_accepted_prefix_without_guessing_default_eos(self):
        for eos, committed, root in (([9], [9], 9), (None, [1], None)):
            with self.subTest(eos=eos):
                raw_request = request()
                raw_request["generation"]["eos_token_ids"] = eos
                trace = [cycle(
                    root_token_id=root, accepted_token_ids=[1, 2, 3],
                    correction_token_id=None, bonus_token_id=4,
                    committed_token_ids=committed)]
                self.api.validate_response(
                    response(output_token_ids=committed, stop_reason="eos"),
                    request=raw_request, cycles=trace)

    def test_unknown_eos_does_not_license_nonterminal_clipping(self):
        raw_request = request()
        raw_request["generation"]["eos_token_ids"] = None
        trace = [cycle(
            accepted_token_ids=[1, 2, 3], correction_token_id=None, bonus_token_id=4,
            committed_token_ids=[1]), target_cycle(1, 8)]
        with self.assertRaises(self.api.ContractError):
            self.api.validate_response(
                response(output_token_ids=[1, 8], stop_reason="eos"),
                request=raw_request, cycles=trace)

    def test_failed_response_preserves_only_final_partial_cycle(self):
        partial = cycle(
            accepted_token_ids=[1, 2, 3], correction_token_id=None, bonus_token_id=4,
            committed_token_ids=[1])
        error = response(
            output_token_ids=[1], status="error", stop_reason="error", error="interrupted")
        self.api.validate_response(error, request=request(), cycles=[partial])
        error["output_token_ids"] = [1, 8]
        with self.assertRaises(self.api.ContractError):
            self.api.validate_response(
                error, request=request(), cycles=[partial, target_cycle(1, 8)])

    def test_tail_bonus_or_correction_can_be_deferred_to_next_root(self):
        cases = [
            ([cycle(accepted_token_ids=[1, 2, 3], correction_token_id=None,
                    bonus_token_id=4, committed_token_ids=[1, 2, 3]), target_cycle(1, 4)],
             [1, 2, 3, 4]),
            ([cycle(committed_token_ids=[1, 2]),
              cycle(cycle_index=1, root_token_id=8, proposed_token_ids=[3],
                    accepted_token_ids=[3], correction_token_id=None,
                    committed_token_ids=[8, 3], proposal_count=1)], [1, 2, 8, 3]),
        ]
        for trace, tokens in cases:
            with self.subTest(tokens=tokens):
                self.api.validate_response(
                    response(output_token_ids=tokens), request=request(), cycles=trace)

    def test_deferred_tail_must_match_next_committed_token(self):
        for first, following, tokens in [
            (cycle(accepted_token_ids=[1, 2, 3], correction_token_id=None,
                   bonus_token_id=4, committed_token_ids=[1, 2, 3]),
             target_cycle(1, 8), [1, 2, 3, 8]),
            (cycle(committed_token_ids=[1, 2]),
             cycle(cycle_index=1, root_token_id=7, proposed_token_ids=[3],
                   accepted_token_ids=[3], correction_token_id=None,
                   committed_token_ids=[7, 3], proposal_count=1), [1, 2, 7, 3]),
        ]:
            with self.subTest(tokens=tokens), self.assertRaises(self.api.ContractError):
                self.api.validate_response(
                    response(output_token_ids=tokens), request=request(), cycles=[first, following])

    def test_deferred_tail_checks_next_nonempty_cycle(self):
        first = cycle(
            accepted_token_ids=[1, 2, 3], correction_token_id=None,
            bonus_token_id=4, committed_token_ids=[1, 2, 3])
        empty = cycle(
            cycle_index=1, proposed_token_ids=[], accepted_token_ids=[],
            correction_token_id=None, committed_token_ids=[], proposal_count=0)
        self.api.validate_response(
            response(), request=request(), cycles=[first, empty, target_cycle(2, 4)])
        with self.assertRaises(self.api.ContractError):
            self.api.validate_response(
                response(output_token_ids=[1, 2, 3, 8]), request=request(),
                cycles=[first, empty, target_cycle(2, 8)])

    def test_terminal_stop_or_error_may_drop_tail(self):
        cases = [
            (3, [9], "length", "ok", [1, 2, 3]),
            (4, [9], "eos", "ok", [1, 9]),
            (4, [9], "error", "error", [1, 2, 3]),
        ]
        for budget, eos, reason, status, committed in cases:
            with self.subTest(reason=reason):
                raw_request = request()
                raw_request["generation"].update(max_new_tokens=budget, eos_token_ids=eos)
                trace = [cycle(
                    proposed_token_ids=committed, accepted_token_ids=committed,
                    correction_token_id=None, bonus_token_id=4,
                    committed_token_ids=committed, proposal_count=len(committed))]
                raw_response = response(output_token_ids=committed, stop_reason=reason, status=status)
                if status == "error":
                    raw_response["error"] = "interrupted"
                self.api.validate_response(raw_response, request=raw_request, cycles=trace)

    def test_fingerprint_is_stable_across_default_spellings(self):
        raw = request()
        explicit = copy.deepcopy(raw)
        explicit["generation"]["suppress_tokens"] = []
        self.assertEqual(self.api.request_fingerprint(raw), self.api.request_fingerprint(explicit))
        explicit["messages"][0]["content"][0]["text"] = "different"
        self.assertNotEqual(self.api.request_fingerprint(raw), self.api.request_fingerprint(explicit))


if __name__ == "__main__":
    unittest.main()
