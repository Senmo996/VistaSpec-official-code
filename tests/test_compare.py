"""Strict comparison must retain mismatches and reject incomparable conditions."""
import copy
import importlib
import unittest

from test_contracts import request, response


class CompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.api = importlib.import_module("sdbench.compare")
        except ModuleNotFoundError:
            cls.api = None

    def setUp(self):
        self.assertIsNotNone(self.api, "sdbench.compare must implement strict output comparison")

    def compare(self, reference=None, candidate=None, **kwargs):
        return self.api.compare_outputs(
            reference or response(), candidate or response(method="sd"),
            reference_request=kwargs.pop("reference_request", request()),
            candidate_request=kwargs.pop("candidate_request", request()), **kwargs)

    def test_identical_tokens_and_conditions_match_across_methods(self):
        result = self.compare()
        self.assertTrue(result["comparable"])
        self.assertTrue(result["matched"])
        self.assertIsNone(result["first_difference"])

    def test_token_mismatch_is_retained_even_if_text_matches(self):
        candidate = response(method="sd", output_token_ids=[1, 8, 3, 4])
        before = copy.deepcopy(candidate)
        result = self.compare(candidate=candidate)
        self.assertFalse(result["matched"])
        self.assertEqual(result["first_difference"], {
            "index": 1, "reference_token_id": 2, "candidate_token_id": 8})
        self.assertEqual(candidate, before)

    def test_prefix_length_difference_reports_missing_token_as_none(self):
        candidate = response(method="sd", output_token_ids=[1, 2, 3])
        result = self.compare(candidate=candidate)
        self.assertFalse(result["matched"])
        self.assertEqual(result["first_difference"], {
            "index": 3, "reference_token_id": 4, "candidate_token_id": None})
        self.assertTrue(result["validation_errors"])

    def test_stop_reason_mismatch_is_not_hidden_by_identical_tokens(self):
        result = self.compare(candidate=response(stop_reason="eos"))
        self.assertFalse(result["matched"])
        self.assertFalse(result["stop_reason_matched"])

    def test_different_request_model_or_generation_is_incomparable(self):
        for name in ("request_id", "model"):
            with self.subTest(field=name):
                result = self.compare(candidate=response(**{name: "different"}))
                self.assertFalse(result["comparable"])
                self.assertFalse(result["matched"])
        other = request()
        other["generation"]["max_new_tokens"] = 5
        result = self.compare(candidate_request=other)
        self.assertFalse(result["comparable"])
        self.assertFalse(result["matched"])

    def test_same_request_id_with_changed_messages_is_incomparable(self):
        other = request()
        other["messages"][0]["content"][0]["text"] = "A different input"
        self.assertFalse(self.compare(candidate_request=other)["comparable"])

    def test_missing_request_extension_differs_from_explicit_null(self):
        other = request()
        other["extension"] = None
        result = self.compare(candidate_request=other)
        self.assertFalse(result["comparable"])
        mismatch = next(item for item in result["condition_mismatches"]
                        if item["field"] == "request.extension")
        self.assertFalse(mismatch["reference_present"])
        self.assertTrue(mismatch["candidate_present"])

    def test_nested_boolean_and_number_conditions_are_not_equal(self):
        for left, right in ((False, 0), (True, 1), (1, 1.0)):
            with self.subTest(left=left, right=right):
                reference_request, candidate_request = request(), request()
                reference_request["extension"] = {"nested": [left]}
                candidate_request["extension"] = {"nested": [right]}
                self.assertFalse(self.compare(
                    reference_request=reference_request,
                    candidate_request=candidate_request)["comparable"])
                result = self.compare(
                    reference_metadata={"config": {"values": [left]}},
                    candidate_metadata={"config": {"values": [right]}})
                self.assertFalse(result["comparable"])

    def test_optional_execution_metadata_must_match(self):
        result = self.compare(reference_metadata={"dtype": "float16", "seed": 1},
                              candidate_metadata={"dtype": "bfloat16", "seed": 1})
        self.assertFalse(result["comparable"])
        self.assertIn("metadata.dtype", [item["field"] for item in result["condition_mismatches"]])

    def test_metadata_missing_field_is_not_equivalent_to_explicit_null(self):
        result = self.compare(reference_metadata={"seed": None}, candidate_metadata={})
        self.assertFalse(result["comparable"])
        self.assertIn("metadata.seed", [item["field"] for item in result["condition_mismatches"]])

    def test_absent_request_evidence_never_claims_matched(self):
        result = self.api.compare_outputs(response(), response())
        self.assertFalse(result["comparable"])
        self.assertFalse(result["matched"])

    def test_error_responses_never_match(self):
        error = response(status="error", stop_reason="error", error="backend failure")
        result = self.compare(reference=error, candidate=error)
        self.assertFalse(result["matched"])
        self.assertFalse(result["comparable"])

    def test_malformed_enum_schema_returns_diagnostics_instead_of_crashing(self):
        for field in ("status", "stop_reason"):
            for bad in ([], {}):
                with self.subTest(field=field, bad=bad):
                    result = self.compare(candidate=response(**{field: bad}))
                    self.assertFalse(result["matched"])
                    self.assertTrue(result["validation_errors"])
        bad_request = request()
        bad_request["messages"][0]["role"] = []
        self.assertFalse(self.compare(candidate_request=bad_request)["matched"])

    def test_non_object_response_and_metadata_return_diagnostics(self):
        for bad in (None, [], "not an object", 7):
            with self.subTest(bad=bad):
                result = self.api.compare_outputs(
                    response(), bad, reference_request=request(), candidate_request=request())
                self.assertFalse(result["matched"])
                self.assertTrue(result["validation_errors"])
        for bad in ([{}], "not an object", 7):
            with self.subTest(metadata=bad):
                result = self.compare(reference_metadata={}, candidate_metadata=bad)
                self.assertFalse(result["matched"])
                self.assertTrue(result["validation_errors"])


if __name__ == "__main__":
    unittest.main()
