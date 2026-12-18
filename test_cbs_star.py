"""Regression tests for CBS* search, objective costs and cache behavior."""

import unittest
from unittest.mock import patch

from cbs_star import CBSStar, CTNode
from cbs_star_conflict_handler import Conflict, Constraint
from cbs_star_runtime_stats import RuntimeStats


class SearchTests(unittest.TestCase):
    """Exercise CBS* search decisions on small deterministic graphs."""

    def test_crossing(self):
        """Check optimal crossing costs and collision freedom for each objective."""
        graph = {0: [1, 2], 1: [0, 3], 2: [0, 3], 3: [1, 2]}

        for objective, cost in (("SOC", 4), ("sol", 4), ("makespan", 3)):
            with self.subTest(objective=objective):
                solver = CBSStar(graph, {0: 0, 1: 1}, {0: 1, 1: 0}, objective)
                paths, info = solver.solve()

                self.assertEqual(info["final_cost"], cost)
                self.assertEqual(solver.problem.solution_cost(paths), cost)

                # Convert public joint paths to the internal representation expected by the
                # conflict checker.
                internal_paths = {
                    meta_agent: (
                        [configuration[0] for configuration in path]
                        if len(meta_agent) == 1
                        else path
                    )
                    for meta_agent, path in paths.items()
                }
                self.assertIsNone(solver.conflict_handler.find_first_conflict(internal_paths))

    def test_child_cost_updates(self):
        """Check the cost of every trial child against full recomputation."""
        graph = {0: [1, 2], 1: [0, 3], 2: [0, 3], 3: [1, 2]}
        for objective in ("sol", "SOC", "makespan"):
            with self.subTest(objective=objective):
                solver = CBSStar(graph, {0: 0, 1: 1}, {0: 1, 1: 0}, objective)
                node_paths = {
                    frozenset([0]): [0, 1],
                    frozenset([1]): [1, 0],
                }
                full_cost = solver.problem.internal_solution_cost
                root = CTNode(frozenset(node_paths), frozenset(), node_paths, full_cost(node_paths))
                conflict = solver.conflict_handler.find_first_conflict(node_paths)

                # Both trials require a longer path, so neither permits a bypass.
                with patch.object(solver.problem, "internal_solution_cost", wraps=full_cost) as cost:
                    repair, children = solver._replan_and_bypass(
                        root, conflict, None, RuntimeStats(root.partition)
                    )
                self.assertIsNone(repair)
                self.assertEqual(len(children), 2)
                self.assertEqual(cost.call_count, 2 if objective == "makespan" else 0)
                for child in children:
                    self.assertEqual(child.cost, full_cost(child.paths))

    def test_infeasible_swap(self):
        """Verify that two agents cannot exchange places on a single edge."""
        solver = CBSStar({0: [1], 1: [0]}, {0: 0, 1: 1}, {0: 1, 1: 0})
        paths, info = solver.solve()

        self.assertIsNone(paths)
        self.assertEqual(info["status"], "no_solution")
        self.assertEqual(info["merge_replan_failures"], 1)

    def test_restart_and_reset(self):
        """Check that a second solve starts with fresh statistics after a restart."""
        graph = {0: [1], 1: [0, 2, 3], 2: [1, 3], 3: [1, 2]}
        solver = CBSStar(graph, {0: 3, 1: 0, 2: 1}, {0: 3, 1: 1, 2: 0}, "SOC")

        first_solution, info = solver.solve(verbose=True)
        second_solution, second_info = solver.solve()

        self.assertTrue(first_solution)
        self.assertGreater(info["restarts"], 0)
        self.assertEqual(first_solution, second_solution)
        self.assertEqual(info["merge_history"], second_info["merge_history"])
        self.assertEqual(second_info["root_low_level_calls"], 3)
        self.assertEqual(second_info["log"], [])

    def test_bypass(self):
        """Verify that a same-cost repair bypasses a split."""
        graph = {0: [1, 3], 1: [0, 2], 2: [1, 3], 3: [0, 2, 4], 4: [3, 5], 5: [4]}
        solver = CBSStar(graph, {0: 3, 1: 1}, {0: 0, 1: 5}, "SOC")
        _, info = solver.solve()

        self.assertGreater(info["bypass_successes"], 0)

    def test_loop_interval(self):
        """Check the different prefix endpoints for vertex and edge conflicts."""
        solver = CBSStar({0: [1], 1: [0]}, {0: 0, 1: 1}, {0: 1, 1: 0})
        paths = {frozenset([0]): [0], frozenset([1]): [1]}
        partition = frozenset(paths)

        # The repeated configuration at time one is eligible only for the edge case.
        for kind, expected in (("vertex", frozenset()), ("edge", partition)):
            conflict = Conflict(kind, 0, 1, 1)
            self.assertEqual(solver._detect_joint_loop(paths, partition, conflict), expected)

    def test_goal_constraint(self):
        """Verify that a vertex constraint delays arrival at the goal."""
        solver = CBSStar({0: [1], 1: [0]}, {0: 0}, {0: 1})
        paths, _, status, cache_hit = solver.planner.plan(
            frozenset([0]), frozenset([Constraint.vertex(0, 1, 1)])
        )

        self.assertEqual(status, "success")
        self.assertFalse(cache_hit)
        self.assertEqual(paths, [0, 0, 1])
        self.assertEqual(solver.problem.export_path(frozenset([0]), paths), [(0,), (0,), (1,)])

    def test_timeout_and_unreachable_goal(self):
        """Distinguish an expired time limit from an unreachable goal."""
        solver = CBSStar({0: [], 1: []}, {0: 0}, {0: 1}, max_runtime_sec=0)
        self.assertEqual(solver.solve()[1]["status"], "timeout")

        solver.max_runtime_sec = None
        self.assertEqual(solver.solve()[1]["status"], "no_solution_at_root")


class CacheTests(unittest.TestCase):
    """Check reuse and isolation of low-level results."""

    def setUp(self):
        """Create an independent two-vertex problem for each cache test."""
        self.meta_agent = frozenset([0])
        self.planner = CBSStar({0: [1], 1: [0]}, {0: 0}, {0: 1}).planner

    def test_hit_skips_search_and_returns_a_copy(self):
        """Check that a cache hit avoids search and returns an independent path."""
        planner = self.planner
        with patch.object(
            planner, "_low_level_search", wraps=planner._low_level_search
        ) as search_mock:
            path, _, status, cache_hit = planner.plan(self.meta_agent, frozenset())
            self.assertEqual((status, cache_hit), ("success", False))
            path.clear()

            # A different agent’s constraint must leave this group’s cache key unchanged.
            unrelated_constraints = frozenset([Constraint.vertex(1, 0, 1)])
            self.assertEqual(
                planner.plan(self.meta_agent, unrelated_constraints), ([0, 1], 0, "success", True)
            )
            search_mock.assert_called_once()

    def test_infeasibility_is_a_cache_hit(self):
        """Verify that a proven failure can be reused."""
        constraints = frozenset([Constraint.vertex(0, 0, 0)])

        self.assertEqual(self.planner.plan(self.meta_agent, constraints)[2:], ("fail", False))
        self.assertEqual(self.planner.plan(self.meta_agent, constraints), (None, 0, "fail", True))

    def test_timeout_does_not_block_retry(self):
        """Verify that an interrupted search leaves the next call free to retry."""
        with patch.object(self.planner, "_low_level_search", return_value=(None, 1, "timeout")):
            self.assertEqual(
                self.planner.plan(self.meta_agent, frozenset())[2:], ("timeout", False)
            )

        self.assertEqual(self.planner.plan(self.meta_agent, frozenset())[2:], ("success", False))


if __name__ == "__main__":
    unittest.main()
