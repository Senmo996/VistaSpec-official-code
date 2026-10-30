"""Synthetic-only checks: never load benchmark questions or gold answers."""
import copy
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest import mock

from PIL import Image


MODULE = Path(__file__).resolve().parents[1] / "sdbench" / "interlv_data.py"
CLI = Path(__file__).resolve().parents[1] / "scripts" / "stage1/prepare_interlv_data.py"


class InterLVDataTests(unittest.TestCase):
    def setUp(self):
        temporary_root = Path(__file__).resolve().parents[1] / "outputs" / "tmp" / "smoke"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(
            prefix=datetime.now().strftime("%Y%m%d-%H%M%S-interlv-unit-"), dir=temporary_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def module(self):
        self.assertTrue(MODULE.exists(), "InterLV data preparation module is missing")
        spec = importlib.util.spec_from_file_location("interlv_data_test", MODULE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def rows():
        return [{"id": i, "question": f"synthetic question {i}",
                 "answer": f"synthetic gold {i}", "entity_qid": f"fixture-entity-{i}"}
                for i in range(5)]

    @staticmethod
    def kb(path="data/image/fixture.png", identifier="fixture-row"):
        return {"id": identifier, "qid": "fixture-kb", "text": "synthetic KB text",
                "image_path": path, "local_image_path": path}

    def test_split_uses_only_ids_and_is_order_independent(self):
        module = self.module()
        rows = self.rows()
        expected = min(range(5), key=lambda i: hashlib.sha256(
            ("interlv-level2-dev-v1:" + str(i)).encode()).digest())
        split = module.select_split(rows)
        self.assertEqual(split, {"dev_ids": [expected], "holdout_ids": sorted(set(range(5)) - {expected})})
        changed = list(reversed(copy.deepcopy(rows)))
        for row in changed:
            row["answer"] = "different synthetic gold"
            row["question"] = "different synthetic input"
            row["entity_qid"] = "different synthetic entity"
        self.assertEqual(module.select_split(changed), split)

    def test_preparation_isolates_gold_preserves_raw_and_permissions(self):
        module = self.module()
        raw = json.dumps(self.rows(), indent=3).encode()
        destination = self.root / "prepared"
        manifest = module.prepare_level2(raw, [self.kb()], destination)
        self.assertEqual((destination / "private" / "level2.original.json").read_bytes(), raw)
        inputs = [json.loads(line) for line in (destination / "private" / "dev_inputs.jsonl").read_text().splitlines()]
        scoring = [json.loads(line) for line in (destination / "private" / "scoring.jsonl").read_text().splitlines()]
        self.assertEqual(len(inputs), 1)
        self.assertEqual(set(inputs[0]), {"id", "question"})
        self.assertEqual(len(scoring), 5)
        self.assertTrue(all(set(row) == {"id", "answer", "entity_qid"} for row in scoring))
        public = json.dumps(manifest)
        for row in self.rows():
            for key in ("question", "answer", "entity_qid"):
                self.assertNotIn(row[key], public)
        self.assertEqual(stat.S_IMODE((destination / "private").stat().st_mode), 0o700)
        for path in (destination / "private").iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(manifest["outputs"][path.name]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertFalse(manifest["ready_for_index"])
        self.assertFalse(manifest["full_pipeline_ready"])
        self.assertEqual(json.loads((destination / "manifest.json").read_text()), manifest)
        with self.assertRaises(FileExistsError):
            module.prepare_level2(raw, [self.kb()], destination)
        self.assertEqual((destination / "private" / "level2.original.json").read_bytes(), raw)

    def test_schema_errors_do_not_echo_content_or_create_output(self):
        module = self.module()
        invalid = [None, {}, [], self.rows() + [self.rows()[0]]]
        for field, value in (("id", True), ("id", "0"), ("question", " "),
                             ("answer", None), ("entity_qid", 3)):
            rows = self.rows()
            rows[0][field] = value
            invalid.append(rows)
        rows = self.rows()
        rows[0]["unexpected_gold"] = "private sentinel"
        invalid.append(rows)
        for index, rows in enumerate(invalid):
            with self.subTest(index=index):
                destination = self.root / str(index)
                with self.assertRaises(module.InterLVDataError) as caught:
                    module.prepare_level2(json.dumps(rows).encode(), [self.kb()], destination)
                self.assertNotIn("private sentinel", str(caught.exception))
                self.assertFalse(destination.exists())
        with self.assertRaises(module.InterLVDataError):
            module.prepare_level2(b"not JSON", [self.kb()], self.root / "bad-json")

    def test_asset_audit_covers_blank_missing_corrupt_and_valid_rows(self):
        module = self.module()
        images = self.root / "images"
        images.mkdir()
        Image.new("RGB", (3, 3)).save(images / "fixture.png")
        (images / "bad.png").write_bytes(b"not an image")
        blank = {"id": "blank", "qid": "fixture-blank", "text": "synthetic blank", "local_image_path": None}
        kb = [self.kb(), self.kb("data/image/bad.png", "corrupt"),
              self.kb("data/image/missing.png", "missing"), blank]
        audit = module.audit_assets(kb, image_root=images)
        self.assertEqual({key: audit[key] for key in ("kb_rows", "declared_images", "original_blank", "present", "missing", "corrupt")},
                         {"kb_rows": 4, "declared_images": 3, "original_blank": 1, "present": 1, "missing": 1, "corrupt": 1})
        self.assertFalse(audit["ready_for_index"])
        self.assertEqual(audit["verified_images"], [{"row_index": 0, "sha256": hashlib.sha256((images / "fixture.png").read_bytes()).hexdigest()}])
        with self.assertRaisesRegex(module.AssetReadinessError, "missing=1.*corrupt=1"):
            module.validate_assets(kb, image_root=images)
        self.assertTrue(module.validate_assets([self.kb(), blank], image_root=images)["ready_for_index"])
        self.assertFalse(module.audit_assets([blank], image_root=images)["ready_for_index"])
        self.assertEqual(module.audit_assets(kb)["missing"], 3)

    def test_asset_rejects_remote_escape_mapping_conflict_and_symlink_escape(self):
        module = self.module()
        images = self.root / "images"
        images.mkdir()
        outside = self.root / "outside.png"
        Image.new("RGB", (3, 3)).save(outside)
        (images / "escape.png").symlink_to(outside)
        for reference in ("../escape.png", "/outside.png", "https://example.invalid/a.png",
                          "data/../../escape.png", "data\\image\\escape.png", "data/image/escape.png"):
            with self.subTest(reference=reference):
                with self.assertRaises(module.InterLVDataError):
                    module.audit_assets([self.kb(reference)], image_root=images)
        with self.assertRaises(module.InterLVDataError):
            module.audit_assets([self.kb("one/fixture.png"), self.kb("two/fixture.png", "second")], image_root=images)
        mismatch = self.kb()
        mismatch["local_image_path"] = "data/image/other.png"
        with self.assertRaises(module.InterLVDataError):
            module.audit_assets([mismatch], image_root=images)
        duplicate = [self.kb(), self.kb("data/image/other.png")]
        with self.assertRaises(module.InterLVDataError):
            module.audit_assets(duplicate, image_root=images)

    def test_cli_checks_pins_decrypts_offline_and_reports_metadata_only(self):
        self.assertTrue(CLI.exists(), "InterLV preparation CLI is missing")
        spec = importlib.util.spec_from_file_location("prepare_interlv_test", CLI)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
        from cryptography.hazmat.primitives import hashes
        rows = [{"id": i, "question": f"synthetic question {i}",
                 "answer": f"synthetic gold {i}", "entity_qid": f"fixture-entity-{i}"}
                for i in range(225)]
        raw = json.dumps(rows).encode()
        salt, nonce = b"0" * 16, b"1" * 12
        key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt,
                         iterations=390000).derive(b"test123")
        encrypted = b"ILVD\x01" + salt + nonce + AESGCM(key).encrypt(nonce, raw, None)
        source = self.root / "source"
        (source / "data").mkdir(parents=True)
        enc = source / "data" / "level2.json.enc"
        kb = source / "data" / "interlv_search_kgdb.jsonl"
        enc.write_bytes(encrypted)
        kb.write_bytes((json.dumps(self.kb()) + "\n").encode())
        args = ["--source-root", str(source), "--output-dir", str(self.root / "result")]
        completed = subprocess.CompletedProcess([], 0, cli.UPSTREAM_REVISION + "\n", "")
        with mock.patch.object(cli.subprocess, "run", return_value=completed), \
                mock.patch.object(cli, "LEVEL2_SHA256", hashlib.sha256(encrypted).hexdigest()), \
                mock.patch.object(cli, "KB_SHA256", hashlib.sha256(kb.read_bytes()).hexdigest()), \
                mock.patch("sys.stdout", new_callable=__import__("io").StringIO) as output:
            self.assertEqual(cli.main(args), 0)
            metadata = json.loads(output.getvalue())
        self.assertEqual(metadata["counts"], {"level2": 225, "dev": 1, "holdout": 224})
        self.assertFalse(metadata["ready_for_index"])
        self.assertNotIn("synthetic question", json.dumps(metadata))
        self.assertEqual((self.root / "result" / "private" / "level2.original.json").read_bytes(), raw)
        # Real CLI has no hash or revision bypass flags; altered sources fail
        # before private payloads or outputs are produced.
        bad_args = ["--source-root", str(source), "--output-dir", str(self.root / "rejected")]
        with mock.patch.object(cli.subprocess, "run", return_value=completed), \
                mock.patch("sys.stderr", new_callable=__import__("io").StringIO) as errors:
            self.assertEqual(cli.main(bad_args), 1)
        self.assertFalse((self.root / "rejected").exists())
        self.assertNotIn("synthetic question", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
