"""Regression tests for the standalone CBS solver."""

import unittest

from cbs import CBS


class CBSTests(unittest.TestCase):
    """Check optimal costs and path validity independently of the solver's helpers."""

    def test_goal_agent_must_move_aside(self):
        """Distinguish a free goal wait under SOL from a charged wait under SOC."""
        # Agent 0 must cross vertex 2. Agent 1 starts at its goal there and
        # can wait one step, move aside to vertex 4, then return at time 3.
        graph = {0: [1], 1: [0, 2], 2: [1, 3, 4], 3: [2], 4: [2]}
        starts = {0: 0, 1: 2}
        goals = {0: 3, 1: 2}

        # Three moves across the corridor plus two moves out and back are
        # necessary. Neither agent can settle permanently before time 3.
        for objective, expected_cost in (("sum_of_loss", 5), ("SOC", 6), ("makespan", 3)):
            with self.subTest(objective=objective):
                solver = CBS(graph, starts, goals, objective=objective, max_runtime_sec=5)
                paths, info = solver.solve()

                self.assertEqual(info["status"], "solution")
                self.assertEqual(info["final_cost"], expected_cost)
                self.assertEqual(set(paths), set(starts))

                # Allow any optimal route, including alternative tie-breaking.
                for agent, path in paths.items():
                    self.assertEqual(path[0], starts[agent])
                    self.assertEqual(path[-1], goals[agent])
                    for source, target in zip(path, path[1:]):
                        if source != target:
                            self.assertIn(target, graph[source])

                # A finished agent keeps occupying its goal.
                previous = None
                for time_step in range(max(map(len, paths.values()))):
                    positions = tuple(
                        paths[agent][min(time_step, len(paths[agent]) - 1)]
                        for agent in (0, 1)
                    )
                    self.assertNotEqual(*positions, msg=f"Vertex conflict at {time_step}")
                    self.assertNotEqual(previous, positions[::-1], f"Swap at {time_step}")
                    previous = positions


if __name__ == "__main__":
    unittest.main()
