"""Synthetic CPU checks: no benchmark answers or questions are fixtures."""
import base64
import copy
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


class BenchmarkRequests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.find_spec("sdbench.benchmarks")
        self.assertIsNotNone(spec, "benchmark request builders must exist")
        from sdbench import benchmarks
        self.api = benchmarks
        self.swe = {
            "instance_id": "org__repo-1", "problem_statement": "Fix the empty input.",
            "repo": "org/repo", "base_commit": "a" * 40,
            "patch": "GOLD_PATCH", "test_patch": "GOLD_TEST_PATCH",
            "hints_text": "PRIVATE_HINT", "FAIL_TO_PASS": ["PRIVATE_TEST"],
            "future_answer_field": {"messages": "SECRET"},
        }

    def test_swe_request_allowlist_and_input_not_mutated(self):
        before = copy.deepcopy(self.swe)
        request = self.api.build_swe_request(
            self.swe, split="dev", dev_task_ids=["org__repo-1"])
        self.assertEqual(request["messages"],
                         [{"role": "user", "content": "Fix the empty input."}])
        self.assertEqual(set(request), {
            "request_id", "benchmark", "task_id", "turn_id", "messages", "generation"})
        for value in ("GOLD_PATCH", "GOLD_TEST_PATCH", "PRIVATE_HINT", "PRIVATE_TEST", "SECRET"):
            self.assertNotIn(value, json.dumps(request))
        self.assertEqual(before, self.swe)

    def test_swe_refuses_non_dev_or_task_not_in_locked_dev_ids(self):
        for split, ids in [("test", ["org__repo-1"]), ("train", ["org__repo-1"]),
                           ("dev", ["another-task"])]:
            with self.subTest(split=split, ids=ids), self.assertRaises(ValueError):
                self.api.build_swe_request(self.swe, split=split, dev_task_ids=ids)
        self.swe["split"] = "test"
        with self.assertRaises(ValueError):
            self.api.build_swe_request(self.swe, split="dev", dev_task_ids=["org__repo-1"])

    def test_missing_and_duplicate_tasks_fail(self):
        for ids in [["missing"], ["org__repo-1", "org__repo-1"], []]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.api.select_tasks([self.swe], ids, id_field="instance_id")
        with self.assertRaises(ValueError):
            self.api.select_tasks([self.swe, self.swe], ["org__repo-1"],
                                  id_field="instance_id")
        self.assertEqual(self.api.select_tasks(
            [self.swe], ["org__repo-1"], id_field="instance_id"), [self.swe])

    def mmbc(self):
        question, password = "Which shape is shown?", "synthetic-key-only"
        data = question.encode()
        key = hashlib.sha256(password.encode()).digest()
        encrypted = base64.b64encode(bytes(c ^ key[i % len(key)]
                                          for i, c in enumerate(data))).decode()
        return {
            "id": 7, "question": encrypted, "canary": password,
            "images": ["https://raw.githubusercontent.com/MMBrowseComp/"
                       "MM-BrowseComp/refs/heads/main/MMBC_images/7.png"],
            "answer": "GOLD_ANSWER", "checklist": ["CL1", "CL2", "CL3"],
            "checklist_property": "1,0,1", "source": ["PRIVATE_SOURCE"],
            "category": "synthetic", "subtask": "synthetic", "level": 1,
            "future_metadata": "SECRET",
        }

    def test_mmbc_question_and_original_local_image_only(self):
        tmp_root = Path("outputs/tmp/smoke")
        tmp_root.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now().strftime("%Y%m%d-%H%M%S") + "-benchmark-unit-"
        with tempfile.TemporaryDirectory(dir=tmp_root, prefix=prefix) as directory:
            root = Path(directory)
            (root / "MMBC_images").mkdir()
            (root / "MMBC_images/7.png").write_bytes(b"synthetic image")
            row = self.mmbc()
            before = copy.deepcopy(row)
            request = self.api.build_mmbrowsecomp_request(row, repository_root=root)
            self.assertEqual(request["messages"][0]["content"], [
                {"type": "text", "text": "Which shape is shown?"},
                {"type": "image", "path": str((root / "MMBC_images/7.png").resolve())},
            ])
            for value in ("GOLD_ANSWER", "CL1", "PRIVATE_SOURCE", "SECRET", "synthetic-key"):
                self.assertNotIn(value, json.dumps(request))
            self.assertEqual(before, row)

    def test_mmbc_missing_image_or_wrong_origin_rejected(self):
        row = self.mmbc()
        with self.assertRaises(ValueError):
            self.api.build_mmbrowsecomp_request(row, repository_root=".")
        for images in [["https://other.example/7.png"],
                       ["https://raw.githubusercontent.com/MMBrowseComp/"
                        "MM-BrowseComp/refs/heads/main/MMBC_images/%2e%2e/README.md"],
                       "not-a-list"]:
            row["images"] = images
            with self.subTest(images=images), self.assertRaises(ValueError):
                self.api.build_mmbrowsecomp_request(row, repository_root=".")

    def test_mmbc_zero_image_question_supported_without_added_hints(self):
        row = self.mmbc()
        row["images"] = []
        request = self.api.build_mmbrowsecomp_request(row, repository_root=".")
        self.assertEqual(request["messages"][0]["content"],
                         [{"type": "text", "text": "Which shape is shown?"}])

    def test_invalid_question_failure_never_echoes_dataset_content(self):
        row = self.mmbc()
        row.update(question="PRIVATE invalid base64 %", images=[])
        with self.assertRaises(ValueError) as captured:
            self.api.build_mmbrowsecomp_request(row, repository_root=".")
        self.assertNotIn("PRIVATE", str(captured.exception))

    def test_symlink_image_cannot_escape_original_image_directory(self):
        tmp_root = Path("outputs/tmp/smoke")
        tmp_root.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now().strftime("%Y%m%d-%H%M%S") + "-benchmark-unit-"
        with tempfile.TemporaryDirectory(dir=tmp_root, prefix=prefix) as directory:
            root = Path(directory)
            (root / "MMBC_images").mkdir()
            (root / "other.png").write_bytes(b"not an original image")
            (root / "MMBC_images/7.png").symlink_to("../other.png")
            with self.assertRaises(ValueError):
                self.api.build_mmbrowsecomp_request(self.mmbc(), repository_root=root)

    def test_screening_counts_labels_without_decrypting_gold(self):
        rows = []
        for i, labels in enumerate(("1,1,0", "1,1,2", "1,0,0", "1,1,0,0", "1,3", "1,1")):
            row = self.mmbc()
            row.update(id=i, checklist_property=labels)
            row["checklist"] = ["encrypted" for _ in labels.split(",")]
            rows.append(row)
        result = self.api.screen_mmbrowsecomp(rows)
        self.assertEqual([r["task_id"] for r in result["candidates"]], ["0", "5"])
        self.assertEqual(result["statistics"]["input_count"], 6)
        self.assertEqual(result["statistics"]["candidate_count"], 2)
        self.assertEqual(result["statistics"]["invalid_count"], 1)
        self.assertEqual(result["statistics"]["mapping_status"], "unconfirmed")
        for candidate in result["candidates"]:
            self.assertEqual(candidate["split"], "unassigned")
            self.assertEqual(candidate["external_image_review"], "pending")
        for secret in ("GOLD_ANSWER", "CL1", "PRIVATE_SOURCE", "SECRET", "synthetic-key"):
            self.assertNotIn(secret, json.dumps(result))

    def test_screening_label_count_mismatch_not_silently_selected(self):
        row = self.mmbc()
        row["checklist_property"] = "1,1"
        result = self.api.screen_mmbrowsecomp([row])
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["statistics"]["invalid_count"], 1)


if __name__ == "__main__":
    unittest.main()
