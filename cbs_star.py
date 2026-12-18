"""Complete CBS with recurring joint-loop detection, bypasses and merge-and-restart."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from time import perf_counter
from typing import Dict, FrozenSet, List, Optional

from cbs_star_runtime_stats import RuntimeStats
from cbs_star_low_level_search import LowLevelSearch
from cbs_star_mapf_problem import InternalPath, MAPFProblem, MetaAgent, SearchTimeout, Vertex
from cbs_star_conflict_handler import Conflict, ConflictHandler, ConflictSignature, Constraint


class CBSStar:
    """CBS* high-level search (Algorithms 1 and 2)."""

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "sum_of_loss",
        max_runtime_sec: Optional[float] = None,
        merge_and_restart: bool = True,
    ):
        """Prepare a fixed MAPF instance and its reusable search helpers."""
        # A merge changes the partition globally and always triggers a restart.
        if not merge_and_restart:
            raise ValueError("CBS* requires merge-and-restart.")
        self.max_runtime_sec = max_runtime_sec

        # Share the graph, goals and precomputed distances across low-level searches.
        self.problem = MAPFProblem(graph, starts, goals, objective)
        self.planner = LowLevelSearch(self.problem)
        self.agents = self.problem.agents
        self.conflict_handler = ConflictHandler(self.agents)

        # Expose the normalized instance through the original solver interface.
        self.graph = self.problem.graph
        self.starts = self.problem.starts
        self.goals = self.problem.goals
        self.objective = self.problem.objective

    def solve(self, verbose: bool = False):
        """Run a fresh search and return (solution or None, diagnostics)."""
        # Start each run with empty caches, a fresh OPEN queue and new counters.
        self.planner.cache.reset()
        runtime_seconds = self.max_runtime_sec

        # Convert the runtime budget in seconds to a shared perf_counter() cutoff.
        time_limit = None if runtime_seconds is None else perf_counter() + runtime_seconds
        partition = frozenset(frozenset([agent]) for agent in self.agents)
        stats = RuntimeStats(partition)
        log = [] if verbose else None

        # A timeout leaves feasibility undecided.
        try:
            status, node = self._search(partition, time_limit, stats, log)
        except SearchTimeout:
            status, node = "timeout", None

        info = {
            "status": status,
            "objective": self.objective,
            "merge_and_restart": True,
            **stats.as_dict(),
            **self.planner.cache.stats(),
            "log": log or [],
        }
        if status in {"solution", "no_solution"}:
            info["optimal"] = True
        if node is None:
            return None, info
        info["final_cost"] = node.cost
        return self.problem.export_solution(node.paths), info

    def _search(self, partition, time_limit, stats: RuntimeStats, log):
        """Algorithm 1. Keep the unconstrained root of the current partition."""
        # Build the initial root from independently optimal singleton paths.
        # If any agent cannot reach its goal alone, the instance is infeasible.
        paths = {}
        for agent in self.agents:
            meta_agent = frozenset([agent])
            path = self._plan_path(meta_agent, frozenset(), time_limit, stats, "root")
            if path is None:
                return "no_solution_at_root", None
            paths[meta_agent] = path

        # Insert the unconstrained root into a fresh CT frontier.
        OPEN = OpenList()
        root = CTNode(partition, frozenset(), paths, self.problem.internal_solution_cost(paths))
        OPEN.push(root)
        stats.record_generated()

        # Expand a minimum-cost CT node and select its earliest conflict.
        # A conflict-free node at the front of OPEN is optimal.
        while OPEN:
            self.problem.check_time_limit(time_limit)
            node = OPEN.pop()
            start_time = perf_counter()
            conflict = self.conflict_handler.find_first_conflict(node.paths)
            stats.record_expansion(perf_counter() - start_time)
            if log is not None:
                log.append(
                    f"Pop CT node {stats.ct_expansions}: cost={node.cost}, "
                    f"partition={[sorted(meta_agent) for meta_agent in node.partition]}, "
                    f"constraints={len(node.constraints)}"
                )
            self.problem.check_time_limit(time_limit)
            if conflict is None:
                return "solution", node

            # Try a bypass before deciding whether to merge or split.
            stats.bypass_attempts += 1
            repair, children = self._replan_and_bypass(node, conflict, time_limit, stats)
            stats.record_trials(repair is not None, len(children))
            if log is not None:
                log.append(
                    f"Conflict {conflict}, feasible split children={len(children)}, "
                    f"bypass={repair is not None}"
                )

            # Give the repaired node priority over other nodes of equal cost.
            if repair is not None:
                if log is not None:
                    log.append("Helpful bypass")
                OPEN.push(repair, bypass=True)
                stats.record_generated()
                continue

            # Both sides of the split failed, so prune this branch only.
            if not children:
                continue

            # Algorithm 2 applies only if this branch previously split on the
            # same spatial conflict at a strictly earlier timestep.
            conflict_signature = self.conflict_handler.spatial_conflict_signature(conflict)
            earliest_split_time = node.conflict_history.get(conflict_signature)
            groups_to_merge = frozenset()
            if earliest_split_time is not None and earliest_split_time < conflict.time:
                self.problem.check_time_limit(time_limit)
                start_time = perf_counter()
                groups_to_merge = self._detect_joint_loop(
                    node.paths, node.partition, conflict, earliest_split_time
                )
                stats.record_loop_check(perf_counter() - start_time)
                self.problem.check_time_limit(time_limit)

            # A joint loop triggers a global merge. Discard all queued nodes
            # because their constraints belong to the previous partition.
            if groups_to_merge:
                merged_group = frozenset().union(*groups_to_merge)
                partition = (node.partition - groups_to_merge) | {merged_group}
                discarded_count = len(OPEN)
                OPEN.clear()

                # Plan jointly from the original starts with no CT constraints.
                # Failure here rules out a solution even without the other groups.
                stats.record_merge(
                    partition,
                    merged_group,
                    groups_to_merge,
                    conflict,
                    earliest_split_time,
                    discarded_count,
                )
                try:
                    path = self._plan_path(merged_group, frozenset(), time_limit, stats, "merge")
                except SearchTimeout:
                    stats.record_merge_outcome("timeout")
                    raise
                merge_outcome = "infeasible" if path is None else "restarted"
                stats.record_merge_outcome(merge_outcome)
                if log is not None:
                    log.append(f"Merge {sorted(merged_group)}: {merge_outcome}")
                if path is None:
                    return "no_solution", None

                # Reuse unaffected paths from the unconstrained root. Paths in
                # the expanded node may still reflect discarded constraints.
                paths = {merged_group: path}
                for meta_agent in sorted(
                    partition - {merged_group}, key=self.problem.ordered_agents
                ):
                    paths[meta_agent] = root.paths[meta_agent]

                # Restart with the new partition, empty constraints and fresh history.
                root = CTNode(
                    partition, frozenset(), paths, self.problem.internal_solution_cost(paths)
                )
                OPEN.push(root)
                stats.record_generated()
                continue

            # Ordinary split. Preserve the earliest split time for each signature.
            # Copy on change so the parent and unrelated branches retain their history.
            child_history = node.conflict_history
            if earliest_split_time is None or conflict.time < earliest_split_time:
                child_history = {**child_history, conflict_signature: conflict.time}

            # Both children inherit the same split history and their own constraints.
            for child in children:
                child.conflict_history = child_history
                OPEN.push(child)
                stats.record_generated()

        # OPEN is empty and every branch has been exhausted.
        return "no_solution", None

    def _replan_and_bypass(self, node, conflict, time_limit, stats):
        """Return a helpful parent repair or the feasible children for splitting."""
        # Use the parent's conflict count as the threshold for both trials.
        parent_conflict_count = self._count_bypass_conflicts(node.paths, time_limit, stats)
        children = []

        # Try each side of the CBS split. A constraint on one agent requires
        # replanning its entire group, while all other paths remain fixed.
        for agent in (conflict.first_agent, conflict.second_agent):
            meta_agent = next(group for group in node.partition if agent in group)
            constraint = self.conflict_handler.constraint_from_conflict(conflict, agent)
            constraints = node.constraints | {constraint}
            path = self._plan_path(meta_agent, constraints, time_limit, stats, "bypass")
            if path is None:
                continue

            # A helpful bypass preserves the group cost and strictly reduces
            # the total conflict count. Counting can stop at the parent's count.
            paths = {**node.paths, meta_agent: path}
            old_cost = self.problem.internal_path_cost(meta_agent, node.paths[meta_agent])
            new_cost = self.problem.internal_path_cost(meta_agent, path)
            if (
                new_cost == old_cost
                and self._count_bypass_conflicts(paths, time_limit, stats, parent_conflict_count)
                < parent_conflict_count
            ):
                # A bypass adopts the path alone, without committing to the split.
                return (
                    CTNode(
                        node.partition, node.constraints, paths, node.cost, node.conflict_history
                    ),
                    [],
                )

            # Only this meta-agent changed. Reuse its two costs for additive
            # objectives. For makespan, another group may set the maximum.
            if self.objective in {"sum_of_loss", "SOC"}:
                cost = node.cost - old_cost + new_cost
            else:
                cost = self.problem.internal_solution_cost(paths)

            # Keep the feasible trial as a child so splitting needs no second replan.
            children.append(CTNode(node.partition, constraints, paths, cost))
        return None, children

    def _detect_joint_loop(
        self,
        paths: Dict[MetaAgent, InternalPath],
        partition: FrozenSet[MetaAgent],
        conflict: Conflict,
        earliest_split_time: int = 0,
    ) -> FrozenSet[MetaAgent]:
        """Return the selected conflicting pair if it repeats before conflict.

        The caller supplies the earliest conflict in paths. A vertex conflict
        excludes the conflicting timestep. For an edge swap, include the
        configuration immediately before the conflicting transition.
        The existing path accessor extends completed paths by goal waiting.

        Start at the earliest recorded split time for this same spatial
        signature. Keep the minimum recorded time, not the latest occurrence:
        on an infinite fixed-partition branch a recurring signature must
        reach unbounded times, so this interval eventually exceeds its finite
        pair-configuration space. Waiting repetitions remain eligible.
        """
        # Identify the two meta-agents whose joint paths must be checked.
        first_meta_agent = next(
            meta_agent for meta_agent in partition if conflict.first_agent in meta_agent
        )
        second_meta_agent = next(
            meta_agent for meta_agent in partition if conflict.second_agent in meta_agent
        )
        if first_meta_agent == second_meta_agent:
            raise ValueError("Conflict within an internally collision-free meta-agent")

        # Stop at the last conflict-free configuration. An edge swap starts
        # at a valid configuration and invalidates the transition out of it.
        if conflict.kind == "vertex":
            last_safe_time = conflict.time - 1
        elif conflict.kind == "edge":
            last_safe_time = conflict.time
        else:
            raise ValueError(f"Unknown conflict type: {conflict.kind!r}")

        # A repetition requires at least two distinct timesteps.
        if last_safe_time <= earliest_split_time:
            return frozenset()

        # Compare the full configurations of both groups, including agents
        # that have already reached their goals and are waiting there.
        first_path, second_path = paths[first_meta_agent], paths[second_meta_agent]
        seen_configurations = set()
        for time_step in range(earliest_split_time, last_safe_time + 1):
            joint_configuration = (
                self.problem.configuration_at(first_path, time_step),
                self.problem.configuration_at(second_path, time_step),
            )
            if joint_configuration in seen_configurations:
                return frozenset((first_meta_agent, second_meta_agent))
            seen_configurations.add(joint_configuration)

        return frozenset()

    def _plan_path(self, meta_agent, constraints, time_limit, stats, phase):
        """Plan for one group and propagate timeouts separately from failure."""
        self.problem.check_time_limit(time_limit)
        start_time = perf_counter()
        path, expansions, status, cache_hit = self.planner.plan(meta_agent, constraints, time_limit)

        # Keep the work already recorded even if planning used up the time budget.
        stats.record_plan(meta_agent, phase, expansions, cache_hit, perf_counter() - start_time)
        if status == "timeout":
            raise SearchTimeout
        self.problem.check_time_limit(time_limit)
        return path

    def _count_bypass_conflicts(self, paths, time_limit, stats, stop_at=None):
        """Count conflicts for the bypass test, including work before a timeout."""
        start_time = perf_counter()
        try:
            return self.conflict_handler.count_conflicts(paths, time_limit, stop_at)
        finally:
            stats.record_conflict_count(perf_counter() - start_time)


class OpenList:
    """Minimum-cost CT frontier with priority for helpful bypasses."""

    def __init__(self):
        """Start with an empty heap and a fresh insertion counter."""
        self._heap = []
        self._insertion_order = itertools.count(1)

    def __len__(self):
        """Return the number of CT nodes waiting for expansion."""
        return len(self._heap)

    def push(self, node: CTNode, *, bypass=False):
        """Queue a CT node by cost, prioritizing bypasses among equal-cost nodes."""
        # Negative indices put bypasses first at equal cost. Ordinary
        # children retain insertion order, and ties never compare CT nodes.
        insertion_order = next(self._insertion_order)
        heapq.heappush(
            self._heap, (node.cost, -insertion_order if bypass else insertion_order, node)
        )

    def pop(self) -> CTNode:
        """Remove and return the highest-priority CT node."""
        return heapq.heappop(self._heap)[2]

    def clear(self):
        """Discard the frontier when a merge changes the partition."""
        self._heap.clear()


@dataclass
class CTNode:
    """Constraint-tree node containing a partition, constraints, and paths."""

    partition: FrozenSet[MetaAgent]
    constraints: FrozenSet[Constraint]
    paths: Dict[MetaAgent, InternalPath]
    cost: int

    # Earliest conflict time at an ordinary CBS split for each spatial
    # signature on this branch since its last merge. Never mutated in place.
    conflict_history: Dict[ConflictSignature, int] = field(default_factory=dict)
