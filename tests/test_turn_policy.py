"""CPU checks for the turn-aware drafter context policy (sdbench/backends/hivis.py)."""
import unittest

from sdbench.backends.hivis import IM_START, turn_keep_mask, turn_segments

SYS, USER, ASSIST = 8948, 872, 77091


def turn(role, body):
    return [IM_START, role] + body


# system, (user, assistant) x 3, current user, generation prompt
IDS = (turn(SYS, [1, 1]) + turn(USER, [10, 10]) + turn(ASSIST, [20]) + turn(USER, [11, 11]) + turn(ASSIST, [21])
       + turn(USER, [12, 12]) + turn(ASSIST, [22]) + turn(USER, [13, 13, 13]) + turn(ASSIST, []))


def visible(keep):
    return [t for t, k in zip(IDS, keep) if k and t not in (IM_START, SYS, USER, ASSIST)]


class TurnPolicyTest(unittest.TestCase):
    def test_segments_cover_sequence(self):
        segments = turn_segments(IDS)
        self.assertEqual([r for r, _, _ in segments], ['system', 'user', 'assistant'] * 1 + ['user', 'assistant'] * 2 + ['user', 'assistant'])
        self.assertEqual(segments[0][1], 0)
        self.assertEqual(segments[-1][2], len(IDS))
        for (_, _, end), (_, start, _) in zip(segments, segments[1:]):
            self.assertEqual(end, start)

    def test_keep_all_is_identity(self):
        self.assertTrue(all(turn_keep_mask(IDS)))

    def test_replies_only(self):
        keep = turn_keep_mask(IDS, observations=0, replies=None)
        self.assertEqual(visible(keep), [1, 1, 20, 21, 22, 13, 13, 13])
        self.assertTrue(keep[-2] and keep[-1])  # generation prompt stays visible

    def test_recent_turns(self):
        keep = turn_keep_mask(IDS, observations=1, replies=1)
        self.assertEqual(visible(keep), [1, 1, 12, 12, 22, 13, 13, 13])

    def test_observations_only(self):
        keep = turn_keep_mask(IDS, observations=None, replies=0)
        self.assertEqual(visible(keep), [1, 1, 10, 10, 11, 11, 12, 12, 13, 13, 13])

    def test_requires_user_turn(self):
        with self.assertRaises(ValueError):
            turn_keep_mask(turn(SYS, [1]))


if __name__ == '__main__':
    unittest.main()
