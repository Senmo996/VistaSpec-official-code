import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.reproduction import download_reproduction_models as download


class DownloadResumeTests(unittest.TestCase):
    def test_partial_resume_preserves_old_paths_and_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / 'old/model/weights'
            new = root / 'new/model/weights'
            old.parent.mkdir(parents=True)
            new.parent.mkdir(parents=True)
            old.write_bytes(b'partial-data')
            old.with_name('weights.aria2').write_bytes(b'control-data')
            with patch.object(download, 'RESUME_FROM', root / 'old'):
                download.adopt_partial(new, {'name': 'model'}, {'path': 'weights', 'sha256': 'fixed'})
            self.assertTrue(old.is_symlink())
            self.assertEqual(old.read_bytes(), b'partial-data')
            self.assertEqual(new.with_name('weights.aria2').read_bytes(), b'control-data')
            self.assertEqual(json.loads(new.with_name('weights.resume.json').read_text())['sha256'], 'fixed')

    def test_missing_control_does_not_move_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / 'old/model/weights'
            old.parent.mkdir(parents=True)
            old.write_bytes(b'partial')
            with patch.object(download, 'RESUME_FROM', root / 'old'), self.assertRaises(ValueError):
                download.adopt_partial(root / 'new/weights', {'name': 'model'}, {'path': 'weights'})
            self.assertFalse(old.is_symlink())
            self.assertEqual(old.read_bytes(), b'partial')

    def test_wrong_mirror_hash_is_rejected_before_download_or_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = {'name': 'model', 'repo_id': 'fixture/model', 'revision': 'fixed'}
            item = {'path': 'weights', 'size': 99, 'sha256': 'original'}
            mirror = {'model': {'weights': {'Size': 99, 'Sha256': 'different', 'Revision': 'mirror'}}}
            with patch.object(download, 'ROOT', root), patch.object(download, 'MIRROR', 'modelscope'), \
                 patch.object(download, 'MIRROR_FILES', mirror), patch.dict(os.environ, TMPDIR=str(root / 'tmp')), \
                 patch.object(download.bootstrap, 'run_command') as command, \
                 patch.object(download, 'adopt_partial') as resume:
                with self.assertRaisesRegex(ValueError, 'differs from pinned manifest'):
                    download.fetch(record, item)
                command.assert_not_called()
                resume.assert_not_called()
