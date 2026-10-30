from copy import deepcopy
import unittest

from sdbench.runner import compare_matrix
from test_worker import CONFIG, Backend, request
from sdbench.worker import execute_requests


class RunnerTest(unittest.TestCase):
    def records(self):
        records = list(execute_requests([request()], CONFIG, lambda _: Backend()))
        records[0]["response"]["metadata"] = {"comparison": {"resolved_generation": {
            "eos_token_ids": [], "max_new_tokens": 1}, "target_revision": "r"}}
        return records

    def test_valid_reference_and_candidate(self):
        records = self.records()
        result = compare_matrix([request()], {"ar": records, "sd": deepcopy(records)}, {"sd": "ar"})
        self.assertTrue(result["passed"])
        self.assertTrue(result["comparisons"][0]["matched"])

    def test_valid_model_defaults_keep_original_request_evidence(self):
        from sdbench.contracts import request_fingerprint
        records = self.records()
        req = request()
        req["generation"]["eos_token_ids"] = None
        response = records[0]["response"]
        response["request"] = req
        response["request_fingerprint"] = request_fingerprint(req)
        response["metadata"]["comparison"]["resolved_generation"]["eos_token_ids"] = [99]
        response["metadata"]["comparison"]["resolved_generation"]["suppress_tokens"] = [88]
        result = compare_matrix([req], {"ar": records, "sd": records}, {"sd": "ar"})
        self.assertTrue(result["passed"], result)
        self.assertIsNone(response["request"]["generation"]["eos_token_ids"])

    def test_missing_or_duplicate_request_cannot_pass(self):
        records = self.records()
        for candidate in ([], records + records):
            result = compare_matrix([request()], {"ar": records, "sd": candidate}, {"sd": "ar"})
            self.assertFalse(result["passed"])

    def test_missing_metadata_cannot_pass(self):
        records = self.records()
        del records[0]["response"]["metadata"]
        result = compare_matrix([request()], {"ar": records, "sd": records}, {"sd": "ar"})
        self.assertFalse(result["passed"])

    def test_changed_trace_or_output_cannot_pass(self):
        records = self.records()
        candidate = deepcopy(records)
        candidate[0]["cycles"][0]["committed_token_ids"] = [8]
        result = compare_matrix([request()], {"ar": records, "sd": candidate}, {"sd": "ar"})
        self.assertFalse(result["passed"])

    def test_invalid_metadata_is_reported_without_crashing(self):
        for invalid in (None, [], "invalid"):
            records = self.records()
            records[0]["response"]["metadata"] = invalid
            result = compare_matrix([request()], {"ar": records, "sd": records}, {"sd": "ar"})
            self.assertFalse(result["passed"])

    def test_absent_trace_and_invalid_resolved_conditions_cannot_pass(self):
        from sdbench.contracts import request_fingerprint
        for alteration in ("trace", "generation", "revision", "eos", "suppression"):
            records = self.records()
            response = records[0]["response"]
            metadata = response["metadata"]["comparison"]
            if alteration == "trace":
                records[0]["cycles"] = None
            elif alteration == "generation":
                metadata["resolved_generation"] = None
            elif alteration == "revision":
                metadata["target_revision"] = None
            elif alteration == "eos":
                response["stop_reason"] = "eos"
                response["request"]["generation"]["eos_token_ids"] = None
                metadata["resolved_generation"]["eos_token_ids"] = [99]
            else:
                metadata["resolved_generation"]["suppress_tokens"] = [4]
            req = response["request"]
            response["request_fingerprint"] = request_fingerprint(req)
            result = compare_matrix([req], {"ar": records, "sd": records}, {"sd": "ar"})
            self.assertFalse(result["passed"], alteration)
            if alteration == "eos":
                self.assertTrue(any("terminal EOS token" in error["error"] for error in result["errors"]))

    def test_sd_without_proposals_is_not_a_complete_smoke(self):
        records = self.records()
        candidate = deepcopy(records)
        candidate[0]["response"]["method"] = "vispec"
        result = compare_matrix([request()], {"ar": records, "sd": candidate}, {"sd": "ar"})
        self.assertFalse(result["passed"])

    def test_one_real_sd_request_cannot_hide_an_ar_only_request(self):
        from sdbench.contracts import request_fingerprint
        records = self.records()
        records[0]["response"]["method"] = "vispec"
        records[0]["response"]["metrics"] = {}
        records[0]["cycles"] = [{
            "cycle_index": 0, "proposal_count": 1, "root_token_id": 4,
            "proposed_token_ids": [5], "accepted_token_ids": [],
            "correction_token_id": 6, "committed_token_ids": [4]}]
        second = self.records()[0]
        req = request("r2")
        req["generation"]["max_new_tokens"] = 2
        response = second["response"]
        response.update(request_id="r2", request=req, request_fingerprint=request_fingerprint(req),
                        output_token_ids=[4, 4], method="vispec", metrics={})
        response["metadata"]["comparison"]["resolved_generation"]["max_new_tokens"] = 2
        second["cycles"].append({**second["cycles"][0], "cycle_index": 1})
        records.append(second)
        result = compare_matrix([request(), req], {"ar": records, "sd": records}, {"sd": "ar"})
        self.assertFalse(result["passed"])

    def test_record_identity_must_match_planned_worker(self):
        records = self.records()
        result = compare_matrix([request()], {"ar": records, "sd": records}, {"sd": "ar"},
                                worker_configs={"ar": CONFIG, "sd": dict(CONFIG, method="vispec")})
        self.assertFalse(result["passed"])

    def test_msd_variants_cannot_pass_with_ar_only_trace(self):
        for method in ("msd", "msd_vskip"):
            with self.subTest(method=method):
                reference = self.records()
                candidate = deepcopy(reference)
                candidate[0]["response"]["method"] = method
                result = compare_matrix([request()], {"ar": reference, "sd": candidate}, {"sd": "ar"})
                self.assertFalse(result["passed"])
                self.assertTrue(any("proposal evidence" in e["error"] for e in result["errors"]))


if __name__ == "__main__":
    unittest.main()
