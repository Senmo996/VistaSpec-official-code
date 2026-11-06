import unittest
from sdbench.miniwob_agent import parse_action


class MiniwobProtocolTests(unittest.TestCase):
    def test_single_action(self):
        value = parse_action('Explanation: Click the field.\n<|FINAL|>click 12 75<|END|>', 160, 210)
        self.assertEqual(value['x'], 12)

    def test_invalid_or_ambiguous_actions(self):
        bad = ['click 160 0','click true 0','click 1 0 extra','type ',
               'click 1 1\nclick 2 2','key rm','scroll left 20 80','click 1.5 2',
               '{"action":"click","x":1,"y":1}']
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_action('Explanation: Act.\n<|FINAL|>' + value + '<|END|>',160,210)

    def test_explanation_and_markers_required(self):
        for value in ['<|FINAL|>type a<|END|>',
                      'Explanation: \n<|FINAL|>type a<|END|>',
                      'Explanation: A.\n<|FINAL|>type a<|END|> trailing']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_action(value,160,210)


if __name__ == '__main__':
    unittest.main()
