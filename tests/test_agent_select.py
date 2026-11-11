"""CPU checks for visually retrieved drafter turns (sdbench/backends/agent_select.py)."""
import tempfile
import unittest
from pathlib import Path

from sdbench.backends.agent_select import retrieve_turns, select_keep_mask
from sdbench.backends.hivis import IM_START

SYS, USER, ASSIST = 8948, 872, 77091


def turn(role, body):
    return [IM_START, role] + body


# system, four past (user, assistant) turns, current user, generation prompt
IDS = turn(SYS, [1]) + sum((turn(USER, [10 + j]) + turn(ASSIST, [20 + j]) for j in range(4)), []) + turn(USER, [99]) + turn(ASSIST, [])


def visible(keep):
    return [t for t, k in zip(IDS, keep) if k and t not in (IM_START, SYS, USER, ASSIST)]


class SelectTest(unittest.TestCase):
    def test_extra_turn_adds_whole_turn(self):
        self.assertEqual(visible(select_keep_mask(IDS, 2, [])), [1, 12, 22, 13, 23, 99])
        self.assertEqual(visible(select_keep_mask(IDS, 2, [0])), [1, 10, 20, 12, 22, 13, 23, 99])

    def test_visual_retrieval_picks_most_similar_older_image(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for j, shade in enumerate([10, 200, 30, 40, 205]):  # turn 4 is current; turn 1 looks alike
                p = Path(d) / f'{j}.png'
                Image.new('RGB', (16, 16), (shade,) * 3).save(p)
                paths.append(str(p))
            turns = [(f'obs {j}', paths[j]) for j in range(5)]
            self.assertEqual(retrieve_turns(turns, recent=2, key='visual', count=1), [1])
            self.assertEqual(retrieve_turns(turns, recent=4, key='visual', count=1), [])

    def test_text_retrieval(self):
        turns = [('a wall left', None), ('a key right', None), ('a door ahead', None), ('a key right far', None)]
        self.assertEqual(retrieve_turns(turns, recent=1, key='text', count=1), [1])


if __name__ == '__main__':
    unittest.main()
