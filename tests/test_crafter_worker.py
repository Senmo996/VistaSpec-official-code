import tempfile
import unittest
from pathlib import Path

from sdbench.balrog_sglang import image_block
from sdbench.crafter_worker import local_messages, normalize_worker_record


class CrafterWorkerTests(unittest.TestCase):
    def record(self, text, stop='eos'):
        return {'response': {'status': 'ok', 'output_text': text,
                'output_token_ids': [1, 2, 3], 'stop_reason': stop,
                'timings': {'model_seconds': 0.5}, 'metrics': {'committed_tokens': 3},
                'metadata': {'input_token_count': 50}}, 'cycles': [{'evidence': True}]}

    def test_only_final_action_executes_and_raw_evidence_survives(self):
        raw = self.record('<|channel>thought\nMaybe <|ACTION|>Do<|END|><channel|><|ACTION|>Move East<|END|><|turn>')
        got = normalize_worker_record(raw, 1.0, ['Do', 'Move East'])
        self.assertEqual(got['action'], 'Move East')
        self.assertIn('Maybe', got['reasoning'])
        self.assertEqual(got['raw_worker_record'], raw)
        self.assertEqual(got['completion_tokens'], 3)
        self.assertEqual(got['model_tokens_per_second'], 6)

    def test_unclosed_thought_preserves_length_tokens_without_action(self):
        raw = self.record('<|channel>thought\n<|ACTION|>Do<|END|>', 'length')
        got = normalize_worker_record(raw, 1.0, ['Do'])
        self.assertIsNone(got['action'])
        self.assertEqual(got['completion_tokens'], 3)
        self.assertEqual(got['finish_reason'], 'length')

    def test_error_with_partial_output_keeps_tokens(self):
        raw = self.record('<|channel>thought\nunfinished', 'error')
        raw['response']['status'] = 'error'
        got = normalize_worker_record(raw, 1.0, ['Do'])
        self.assertEqual(got['status'], 'error')
        self.assertEqual(got['completion_tokens'], 3)
        self.assertFalse(got['retry'])

    def test_observed_missing_bar_alias_is_unambiguous_and_audited(self):
        raw = self.record('<|channel>thought\nplan<channel|><|ACTION>Move North<|END|><turn|>')
        got = normalize_worker_record(raw, 1.0, ['Move North'])
        self.assertEqual(got['action'], 'Move North')
        self.assertEqual(got['action_parse_policy'], 'missing_action_bar_alias')
        self.assertEqual(got['raw_worker_record'], raw)
        self.assertIn('<|ACTION>', got['content'])

    def test_alias_does_not_allow_multiple_or_unknown_actions(self):
        for content in ('<|ACTION>Move North<|END|><|ACTION|>Do<|END|>',
                        '<|ACTION>Invented<|END|>'):
            got = normalize_worker_record(self.record(content), 1.0, ['Move North', 'Do'])
            self.assertIsNone(got['action'])

    def test_local_image_must_match_frozen_archive(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'observation-000.png'
            Image.new('RGB', (2, 2)).save(path)
            messages = [{'role': 'user', 'content': [image_block(path)]}]
            got = local_messages(messages, directory)
            self.assertEqual(got[0]['content'][0], {'type': 'image', 'path': str(path.resolve())})
            self.assertEqual(messages[0]['content'][0]['type'], 'image_url')
            path.unlink()
            with self.assertRaises(ValueError):
                local_messages(messages, directory)


if __name__ == '__main__':
    unittest.main()
