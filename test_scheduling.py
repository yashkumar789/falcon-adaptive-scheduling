import unittest

import numpy as np

from replay import arrivals, replay
from traversal import Config, search


class SchedulingTests(unittest.TestCase):
    def test_exact_on_connected_graph_with_full_beam(self):
        graph = [[1, 2], [0, 3], [3, 4], [4], [0]]
        for adaptive in (False, True):
            result = search(graph, [8, 4, 3, 1, 2], 0, Config(3, 1, 5, adaptive), k=2)
            self.assertEqual(result.ids, [3, 4])
            self.assertEqual(result.visits, 5)
            self.assertEqual(sum(row[1] for row in result.trace), 4)

    def test_wait_for_late_group(self):
        graph = [[1, 2], [3], [4], [], []]
        result = search(graph, [8, 4, 5, 2, 1], 0, Config(2, 1, 3), k=1)
        self.assertEqual(result.ids, [4])

    def test_feedback_shrinks_on_unproductive_groups(self):
        result = search([[1], [0]], [2, 1], 0, Config(4, 1, 2, True), k=1)
        self.assertEqual(result.trace[-1][-1], 3)

    def test_four_lanes_and_fifo(self):
        costs = {1: [10] * 5, 4: [4] * 5}
        events = replay([0] * 5, costs, "parallel", 5)
        self.assertEqual(events[:, 2].tolist(), [0, 0, 0, 0, 10])
        serial = replay([0] * 5, costs, "serial", 5)
        self.assertEqual(serial[:, 3].tolist(), [4, 8, 12, 16, 20])

    def test_capacity_and_no_early_dispatch(self):
        for mode in ("steady", "bursty"):
            times = arrivals(64, 3, mode)
            for policy in ("serial", "parallel", "age", "depth"):
                runs = replay(times, {1: [13] * 64, 4: [5] * 64}, policy, 6)
                self.assertTrue(np.all(runs[:, 2] >= times))
                for tick in runs[:, 2]:
                    active = (runs[:, 2] <= tick) & (tick < runs[:, 3])
                    self.assertLessEqual(runs[active, 4].sum(), 4)


if __name__ == "__main__":
    unittest.main()
