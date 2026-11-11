"""CPU checks for MSD long-context drafter prefill chunking (sdbench/backends/agent_msd.py)."""
import unittest

from sdbench.backends.agent_msd import IMAGE_PAD, VISION_END, VISION_START, chunk_bounds


def sequence():
    img = [VISION_START] + [IMAGE_PAD] * 7 + [VISION_END]
    return [1] * 5 + img + [2] * 3 + img + [3] * 10  # image spans at 5..13 and 17..25


class ChunkTest(unittest.TestCase):
    def test_boundaries_avoid_image_spans_and_cover_everything(self):
        ids = sequence()
        for chunk in (1, 3, 4, 8, 10, 12, 50):
            bounds = chunk_bounds(ids, chunk)
            self.assertEqual(bounds[0][0], 0)
            self.assertEqual(bounds[-1][1], len(ids))
            for (a, b), (c, _) in zip(bounds, bounds[1:]):
                self.assertEqual(b, c)
            for a, b in bounds:
                self.assertLess(a, b)
                self.assertFalse(5 < b <= 13 or 17 < b <= 25, (chunk, bounds))  # never ends inside a span

    def test_text_only_is_plain_chunking(self):
        self.assertEqual(chunk_bounds([1] * 10, 4), [(0, 4), (4, 8), (8, 10)])


if __name__ == '__main__':
    unittest.main()
