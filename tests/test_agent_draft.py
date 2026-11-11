"""CPU checks for the visual-history feature offset helpers (sdbench/backends/agent_draft.py)."""
import unittest

from sdbench.backends.agent_draft import benchmark_key, past_image_count


def user(*blocks):
    return {'role': 'user', 'content': list(blocks)}


IMG = {'type': 'image', 'path': 'x.png'}
TXT = {'type': 'text', 'text': 'obs'}


class AgentDraftHelpersTest(unittest.TestCase):
    def test_past_images_exclude_current(self):
        request = {'messages': [{'role': 'system', 'content': 's'}, user(TXT, IMG), {'role': 'assistant', 'content': 'a'},
                                user(TXT, IMG), {'role': 'assistant', 'content': 'b'}, user(TXT, IMG)]}
        self.assertEqual(past_image_count(request), 2)

    def test_no_images_is_zero(self):
        self.assertEqual(past_image_count({'messages': [user(TXT)]}), 0)
        self.assertEqual(past_image_count({'messages': [user(TXT, IMG)]}), 0)

    def test_benchmark_mapping(self):
        self.assertEqual(benchmark_key({'benchmark': 'balrog-stage2'}), 'balrog')
        self.assertEqual(benchmark_key({'benchmark': 'vagen-sokoban-stage2'}), 'sokoban')
        self.assertEqual(benchmark_key({'benchmark': 'osworld'}), 'osworld')
        with self.assertRaises(ValueError):
            benchmark_key({'benchmark': 'scienceqa'})


if __name__ == '__main__':
    unittest.main()
