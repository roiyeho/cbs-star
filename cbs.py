"""Standalone CBS for sum of loss (SOL), sum of costs (SOC) and makespan.

Use CBS(graph, starts, goals, max_runtime_sec=30).solve() to get paths and
benchmark statistics. Vertices must be hashable and edges have unit duration.

For direct helper access, use solver.problem.solution_cost(paths),
solver.conflict_handler.find_first_conflict(paths) or solver.planner.plan(agent, constraints).
The optional time_limit for helpers is an absolute time.perf_counter() cutoff.
Split children reuse trial plans, so conflict_low_level_calls remains zero.
"""

from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Hashable, List, Optional, Sequence, Set, Tuple

Vertex = Hashable
Path = Tuple[Vertex, ...]


class CBS:
    """Conflict-based search with helpful bypasses and single-agent A*.

    The default sum-of-loss objective charges every step except waiting at
    the goal. Use objective="SOC" to minimize the sum of final arrival
    times, including any goal waits before an agent leaves again.
    Makespan minimizes the longest path. Standard CBS may run
    indefinitely on infeasible instances, so use max_runtime_sec to bound it.
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "sum_of_loss",
        max_runtime_sec: Optional[float] = None,
    ):
        """Prepare one instance for repeated searches with independent statistics."""
        self.problem = MAPFProblem(graph, starts, goals, objective)
        self.planner = LowLevelSearch(self.problem)
        self.conflict_handler = ConflictHandler(self.problem.agents)
        self.max_runtime_sec = max_runtime_sec

        # Preserve the instance attributes used by benchmark drivers.
        self.graph = self.problem.graph
        self.starts = self.problem.starts
        self.goals = self.problem.goals
        self.objective = self.problem.objective
        self.agents = self.problem.agents

    def solve(self, verbose: bool = False):
        """Return (agent paths or None, diagnostics) for a fresh search.

        Paths are tuples indexed by timestep. Check diagnostics["status"]
        to distinguish timeout, no_solution_at_root, no_solution and solution.
        """
        # All planning calls share the same wall-clock budget.
        runtime_seconds = self.max_runtime_sec
        time_limit = None if runtime_seconds is None else time.perf_counter() + runtime_seconds
        self.planner.cache.clear()
        stats = RuntimeStats()
        log = [] if verbose else None

        try:
            status, node = self._search(time_limit, stats, log)
        except SearchTimeout:
            status, node = "timeout", None

        # An interrupted search makes no claim about feasibility.
        final_cost = node.cost if node is not None else None
        info = stats.as_dict(self.objective, len(self.agents), len(self.planner.cache))
        info.update(
            status=status,
            optimal=status != "timeout",
            final_cost=final_cost,
            sum_of_loss_cost=final_cost if self.objective == "sum_of_loss" else None,
            log=log or [],
        )
        return (node.paths if node is not None else None), info

    def _search(self, time_limit, stats, log):
        """Expand minimum-cost CT nodes until a solution is found or OPEN empties."""
        # The unconstrained root provides a lower bound for every solution.
        paths = {}
        for agent in self.agents:
            path = self._plan_path(agent, frozenset(), time_limit, stats, "root")
            if path is None:
                return "no_solution_at_root", None
            paths[agent] = path

        root = CTNode(frozenset(), paths, self.problem.solution_cost(paths))
        OPEN = OpenList()
        OPEN.push(root)
        stats.record_generated(len(OPEN))

        while OPEN:
            if self.problem.timed_out(time_limit):
                raise SearchTimeout

            # A conflict-free node at the front of OPEN has optimal cost.
            node = OPEN.pop()
            start_time = time.perf_counter()
            conflict = self.conflict_handler.find_first_conflict(node.paths)
            stats.record_expansion(time.perf_counter() - start_time)
            if log is not None:
                log.append(
                    f"Expand CT node {stats.ct_expansions}: cost={node.cost}, "
                    f"constraints={len(node.constraints)}, conflict={conflict}"
                )
            if conflict is None:
                return "solution", node

            # A successful repair replaces the node ahead of equal-cost alternatives.
            stats.bypass_attempts += 1
            repair, children = self._replan_and_bypass(node, conflict, time_limit, stats, log)
            if repair is not None:
                OPEN.push(repair, bypass=True)
                stats.bypass_successes += 1
                stats.record_generated(len(OPEN))
                continue

            # The two constraints cover every resolution of this conflict.
            if not children:
                stats.bypass_dead_end_prunes += 1
                if log is not None:
                    log.append("  both bypass trial children infeasible; prune CT branch")
                continue

            # The trials already produced the optimal path for each feasible child.
            for child in children:
                OPEN.push(child)
                stats.record_generated(len(OPEN))

        return "no_solution", None

    def _replan_and_bypass(self, node, conflict, time_limit, stats, log):
        """Return the first helpful repair or all feasible ordinary CBS children."""
        parent_conflict_count = self._count_bypass_conflicts(node.paths, time_limit, stats)
        children = []

        for agent in (conflict.first_agent, conflict.second_agent):
            # The new constraint affects only one agent. Share the other immutable paths.
            constraint = self.conflict_handler.constraint_from_conflict(conflict, agent)
            constraints = node.constraints | {constraint}
            path = self._plan_path(agent, constraints, time_limit, stats, "bypass")
            if path is None:
                if log is not None:
                    log.append(f"  child for agent {agent}: pruned")
                continue

            paths = {**node.paths, agent: path}
            old_cost = self.problem.path_cost(agent, node.paths[agent])
            new_cost = self.problem.path_cost(agent, path)

            # A bypass keeps the parent's constraints and strictly reduces conflicts.
            if new_cost == old_cost:
                candidate_conflict_count = self._count_bypass_conflicts(
                    paths, time_limit, stats, parent_conflict_count
                )
                if candidate_conflict_count < parent_conflict_count:
                    if log is not None:
                        log.append(
                            f"  helpful bypass: agent={agent}, conflicts={parent_conflict_count}->{candidate_conflict_count}, "
                            f"constraints={len(node.constraints)}"
                        )
                    return CTNode(node.constraints, paths, node.cost), []

            # SOL and SOC sum individual costs. Another path may determine makespan.
            cost = (
                node.cost - old_cost + new_cost
                if self.objective in {"sum_of_loss", "SOC"}
                else self.problem.solution_cost(paths)
            )
            children.append(CTNode(constraints, paths, cost))

        return None, children

    def _plan_path(self, agent, constraints, time_limit, stats, phase):
        """Plan for one agent and propagate timeouts separately from infeasibility."""
        if self.problem.timed_out(time_limit):
            raise SearchTimeout

        start_time = time.perf_counter()
        path, expansions, status, cache_hit = self.planner.plan(agent, constraints, time_limit)
        stats.record_plan(phase, expansions, cache_hit, time.perf_counter() - start_time)
        if status == "timeout":
            raise SearchTimeout
        return path

    def _count_bypass_conflicts(self, paths, time_limit, stats, stop_at=None):
        """Measure conflict counting even when the search runs out of time."""
        start_time = time.perf_counter()
        try:
            return self.conflict_handler.count_conflicts(paths, time_limit, stop_at)
        finally:
            stats.record_conflict_count(time.perf_counter() - start_time)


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


class LowLevelSearch:
    """Find optimal single-agent paths and reuse completed results across CT branches."""

    def __init__(self, problem: MAPFProblem):
        """Keep immutable paths in a cache scoped to this problem."""
        self.problem = problem
        self.cache: Dict[Tuple[int, FrozenSet[Constraint]], CachedSearchResult] = {}

    def plan(
        self,
        agent: int,
        constraints: FrozenSet[Constraint],
        time_limit: Optional[float] = None,
    ) -> Tuple[Optional[Path], int, str, bool]:
        """Return (path, expansions, status, cache_hit) for one agent."""
        # Other agents' constraints cannot affect this search, so excluding them
        # makes equivalent CT nodes share the same immutable cache key.
        relevant_constraints = frozenset(
            constraint for constraint in constraints if constraint.agent == agent
        )

        cache_key = (agent, relevant_constraints)
        cached_result = self.cache.get(cache_key)

        if cached_result is not None:
            return cached_result.path, 0, cached_result.status, True

        path, expansions, status = self._low_level_search(
            agent,
            relevant_constraints,
            time_limit,
        )

        # A timeout depends on the remaining wall-clock budget and is not a
        # reusable statement about feasibility, so timeout results are excluded.
        if status != "timeout":
            self.cache[cache_key] = CachedSearchResult(
                path=path,
                status=status,
            )

        return path, expansions, status, False

    def _low_level_search(
        self,
        agent: int,
        constraints: FrozenSet[Constraint],
        time_limit: Optional[float] = None,
    ) -> Tuple[Optional[Path], int, str]:
        """Run constrained time-expanded A* with a timeless suffix search.

        Once all temporal constraints have expired, the remaining problem is
        solved in the finite timeless graph. Returns ``(path, expansions,
        status)``, where status is ``"success"``, ``"fail"``, or ``"timeout"``.
        """
        start = self.problem.starts[agent]
        goal = self.problem.goals[agent]
        h_start = self.problem.heuristic(agent, start)

        if h_start >= 10**9:
            return None, 0, "fail"

        constraint_index = self._compile_constraints(constraints)

        if start in constraint_index.vertex.get(0, frozenset()):
            return None, 0, "fail"

        start_state = (start, 0)
        tie_breaker = itertools.count()
        open_list = [(h_start, h_start, 0, next(tie_breaker), start, 0)]

        best_g: Dict[Tuple[Vertex, int], int] = {start_state: 0}
        parent: Dict[
            Tuple[Vertex, int],
            Optional[Tuple[Vertex, int]],
        ] = {start_state: None}

        best_path: Optional[Path] = None
        best_cost = 10**18
        expansions = 0

        while open_list:
            if self.problem.timed_out(time_limit):
                return None, expansions, "timeout"

            f, _h, g, _tie_breaker, vertex, time_step = heapq.heappop(open_list)
            state = (vertex, time_step)

            # Best-g suppression occurs before insertion, but a better route
            # may still make an older heap entry stale before it is popped.
            if g != best_g.get(state):
                continue

            # A completed prefix-plus-suffix candidate is optimal once no OPEN
            # node has an f-value below its cost.
            if best_path is not None and best_cost <= f:
                return best_path, expansions, "success"

            expansions += 1

            if vertex == goal and self._can_wait_at_goal(vertex, time_step, constraint_index):
                return (
                    self._reconstruct_path(parent, state, timed=True),
                    expansions,
                    "success",
                )

            if constraint_index.latest_time < time_step:
                # Once all constraints expire, a vertex alone identifies a state.
                suffix, suffix_expansions, suffix_status = self._shortest_path_no_time(
                    agent,
                    vertex,
                    goal,
                    time_limit,
                )
                expansions += suffix_expansions

                if suffix_status == "timeout":
                    return None, expansions, "timeout"

                if suffix is not None:
                    prefix = self._reconstruct_path(parent, state, timed=True)

                    # The suffix begins at the prefix's final vertex; omit its
                    # first element to avoid duplicating that configuration.
                    candidate_path = prefix + suffix[1:]
                    candidate_cost = g + self.problem.path_cost(agent, suffix)

                    if candidate_cost < best_cost:
                        best_path = candidate_path
                        best_cost = candidate_cost

                continue

            # Waiting is added explicitly. dict.fromkeys also removes a
            # duplicate if the input graph already contains a self-loop.
            possible_targets = tuple(dict.fromkeys((vertex, *self.problem.graph.get(vertex, ()))))

            for target in possible_targets:
                if self.problem.timed_out(time_limit):
                    return None, expansions, "timeout"

                # Check destination occupancy at arrival and the edge at departure.
                if target in constraint_index.vertex.get(time_step + 1, frozenset()):
                    continue

                if (vertex, target) in constraint_index.edge.get(time_step, frozenset()):
                    continue

                next_state = (target, time_step + 1)
                new_g = g + self.problem.transition_cost(agent, vertex, target)

                if new_g >= best_g.get(next_state, 10**18):
                    continue

                h = self.problem.heuristic(agent, target)
                if h >= 10**9:
                    continue

                best_g[next_state] = new_g
                parent[next_state] = state
                heapq.heappush(
                    open_list,
                    (
                        new_g + h,
                        h,
                        new_g,
                        next(tie_breaker),
                        target,
                        time_step + 1,
                    ),
                )

        if best_path is not None:
            return best_path, expansions, "success"

        return None, expansions, "fail"

    def _shortest_path_no_time(
        self,
        agent: int,
        start: Vertex,
        goal: Vertex,
        time_limit: Optional[float] = None,
    ) -> Tuple[Optional[Path], int, str]:
        """Find a shortest path in the timeless single-agent graph.

        Returns ``(path, expansions, status)``, where status is ``"success"``,
        ``"fail"``, or ``"timeout"``.
        """
        h_start = self.problem.heuristic(agent, start)
        if h_start >= 10**9:
            return None, 0, "fail"

        tie_breaker = itertools.count()
        open_list = [(h_start, h_start, 0, next(tie_breaker), start)]
        best_g = {start: 0}
        parent: Dict[Vertex, Optional[Vertex]] = {start: None}
        expansions = 0

        while open_list:
            if self.problem.timed_out(time_limit):
                return None, expansions, "timeout"

            _f, _h, g, _tie_breaker, vertex = heapq.heappop(open_list)

            # A vertex may have been inserted before a cheaper route to the
            # same vertex was found; discard that stale heap entry.
            if g != best_g.get(vertex):
                continue

            expansions += 1

            if vertex == goal:
                return (
                    self._reconstruct_path(parent, vertex),
                    expansions,
                    "success",
                )

            for target in self.problem.graph.get(vertex, ()):
                new_g = g + self.problem.transition_cost(agent, vertex, target)

                if new_g >= best_g.get(target, 10**18):
                    continue

                h = self.problem.heuristic(agent, target)
                if h >= 10**9:
                    continue

                best_g[target] = new_g
                parent[target] = vertex
                heapq.heappush(
                    open_list,
                    (new_g + h, h, new_g, next(tie_breaker), target),
                )

        return None, expansions, "fail"

    @staticmethod
    def _compile_constraints(
        constraints: FrozenSet[Constraint],
    ) -> ConstraintIndex:
        """Index one agent's vertex and edge constraints by timestep."""
        vertex: Dict[int, Set[Vertex]] = {}
        edge: Dict[int, Set[Tuple[Vertex, Vertex]]] = {}
        latest_time = -1

        for constraint in constraints:

            latest_time = max(latest_time, constraint.time)

            if constraint.kind == "vertex":
                vertex.setdefault(constraint.time, set()).add(constraint.source)
            elif constraint.kind == "edge":
                if constraint.target is None:
                    raise ValueError("Edge constraint is missing its target")
                edge.setdefault(constraint.time, set()).add((constraint.source, constraint.target))
            else:
                raise ValueError(f"Unknown constraint kind: {constraint.kind}")

        # Freeze the indexed buckets so the compiled representation cannot be
        # modified accidentally after it is handed to the low-level search.
        return ConstraintIndex(
            latest_time=latest_time,
            vertex={time_step: frozenset(vertices) for time_step, vertices in vertex.items()},
            edge={time_step: frozenset(edges) for time_step, edges in edge.items()},
        )

    @staticmethod
    def _can_wait_at_goal(
        vertex: Vertex,
        time_step: int,
        constraint_index: ConstraintIndex,
    ) -> bool:
        """Return whether the agent may wait at ``vertex`` forever from ``time_step``."""
        # Waiting traverses no directed edge, so only future vertex constraints
        # can invalidate an otherwise terminal goal configuration.
        for constrained_time, vertices in constraint_index.vertex.items():
            if constrained_time >= time_step and vertex in vertices:
                return False
        return True

    @staticmethod
    def _reconstruct_path(parent, state, *, timed=False):
        """Follow parent pointers, dropping time only from time-expanded states."""
        path = []
        while state is not None:
            path.append(state[0] if timed else state)
            state = parent[state]
        path.reverse()
        return tuple(path)


class ConflictHandler:
    """Scan paths in a fixed order to select conflicts and score bypasses."""

    def __init__(self, agents):
        """Use sorted agent IDs to break ties without comparing vertices."""
        self.agents = tuple(sorted(agents))

    def find_first_conflict(
        self,
        paths: Dict[int, Path],
    ) -> Optional[Conflict]:
        """Return the earliest vertex or edge-swap conflict in ``paths``.

        Per timestep, hash maps index occupied vertices and directed moves, so
        conflict detection takes O(Tn) rather than comparing every agent pair.
        """
        final_time = max(
            (len(path) - 1 for path in paths.values()),
            default=0,
        )

        for time_step in range(final_time + 1):
            # Map each occupied vertex to the first agent seen there. Because
            # agents are scanned in sorted order, ties remain deterministic.
            first_agent_at_vertex: Dict[Vertex, int] = {}
            best_vertex_conflict: Optional[Tuple[int, int, Vertex]] = None

            for agent in self.agents:
                vertex = self._vertex_at(paths[agent], time_step)
                occupant = first_agent_at_vertex.get(vertex)

                if occupant is None:
                    first_agent_at_vertex[vertex] = agent
                    continue

                candidate = (occupant, agent, vertex)
                if best_vertex_conflict is None or candidate[:2] < best_vertex_conflict[:2]:
                    best_vertex_conflict = candidate

            if best_vertex_conflict is not None:
                first_agent, second_agent, vertex = best_vertex_conflict
                return Conflict(
                    kind="vertex",
                    first_agent=first_agent,
                    second_agent=second_agent,
                    time=time_step,
                    vertex=vertex,
                )

            if time_step == final_time:
                continue

            # Record directed moves and detect a swap by looking up the
            # reverse edge, avoiding an O(n^2) pairwise scan.
            agent_by_move: Dict[Tuple[Vertex, Vertex], int] = {}
            best_edge_swap: Optional[Tuple[int, int, Vertex, Vertex, Vertex, Vertex]] = None

            for agent in self.agents:
                source = self._vertex_at(paths[agent], time_step)
                target = self._vertex_at(paths[agent], time_step + 1)

                if source == target:
                    continue

                other_agent = agent_by_move.get((target, source))
                if other_agent is not None:
                    # IDs are scanned in ascending order, so the earlier move
                    # belongs to the lower-numbered agent.
                    candidate = (other_agent, agent, target, source, source, target)

                    if best_edge_swap is None or candidate[:2] < best_edge_swap[:2]:
                        best_edge_swap = candidate

                agent_by_move[(source, target)] = agent

            if best_edge_swap is not None:
                (
                    first_agent,
                    second_agent,
                    first_source,
                    first_target,
                    second_source,
                    second_target,
                ) = best_edge_swap
                return Conflict(
                    kind="edge",
                    first_agent=first_agent,
                    second_agent=second_agent,
                    time=time_step,
                    first_source=first_source,
                    first_target=first_target,
                    second_source=second_source,
                    second_target=second_target,
                )

        return None

    @staticmethod
    def constraint_from_conflict(
        conflict: Conflict,
        agent: int,
    ) -> Constraint:
        """Create the branch constraint for ``agent`` from ``conflict``."""
        if conflict.kind == "vertex":
            return Constraint.vertex(
                agent,
                conflict.vertex,
                conflict.time,
            )

        if conflict.kind == "edge":
            if agent == conflict.first_agent:
                return Constraint.edge(
                    agent,
                    conflict.first_source,
                    conflict.first_target,
                    conflict.time,
                )

            if agent == conflict.second_agent:
                return Constraint.edge(
                    agent,
                    conflict.second_source,
                    conflict.second_target,
                    conflict.time,
                )

        raise ValueError("Agent is not involved in the conflict")

    def count_conflicts(
        self,
        paths: Dict[int, Path],
        time_limit: Optional[float] = None,
        stop_at: Optional[int] = None,
    ) -> int:
        """Count pairwise vertex/swap events, extending shorter paths at goals.

        Stop early if a candidate cannot improve the parent conflict count.
        """
        final_time = max((len(path) - 1 for path in paths.values()), default=0)
        conflict_count = 0

        for time_step in range(final_time + 1):
            if MAPFProblem.timed_out(time_limit):
                raise SearchTimeout("Bypass conflict counting timed out")

            # Each additional occupant conflicts with all previous occupants.
            occupancy_counts: Dict[Vertex, int] = {}
            move_counts: Dict[Tuple[Vertex, Vertex], int] = {}
            for agent in self.agents:
                source = self._vertex_at(paths[agent], time_step)
                conflict_count += occupancy_counts.get(source, 0)
                occupancy_counts[source] = occupancy_counts.get(source, 0) + 1

                # Count a swap when the reverse move has already been seen.
                if time_step < final_time:
                    target = self._vertex_at(paths[agent], time_step + 1)
                    if source != target:
                        conflict_count += move_counts.get((target, source), 0)
                        move = (source, target)
                        move_counts[move] = move_counts.get(move, 0) + 1

                if stop_at is not None and conflict_count >= stop_at:
                    return conflict_count
        return conflict_count

    @staticmethod
    def _vertex_at(path: Sequence[Vertex], time_step: int) -> Vertex:
        """Return a path location, extending the path by waiting at its end."""
        return path[time_step] if time_step < len(path) else path[-1]


class MAPFProblem:
    """Graph data, objective functions and admissible goal distances."""

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "sum_of_loss",
    ):
        """Initialize the MAPF instance and precompute goal-distance tables."""
        if set(starts) != set(goals):
            raise ValueError("starts and goals must contain the same agents")

        # A goal wait is free under SOL even if the agent later leaves.
        # SOC charges such waits, so it cannot be treated as an alias.
        objective_key = objective.strip().lower().replace("-", "_").replace(" ", "_")
        if objective_key in {"sum_of_loss", "sol", "loss"}:
            normalized_objective = "sum_of_loss"
        elif objective_key == "makespan":
            normalized_objective = "makespan"
        elif objective_key in {"soc", "sum_of_costs", "sum_of_cost"}:
            normalized_objective = "SOC"
        else:
            raise ValueError(
                f"Unknown objective {objective!r}. Choose 'sum_of_loss', 'SOC' or 'makespan'."
            )

        # Copy the graph and remove duplicate outgoing edges without changing
        # their original order, which keeps tie-breaking deterministic.
        self.graph = {vertex: list(dict.fromkeys(neighbors)) for vertex, neighbors in graph.items()}
        self.starts = dict(starts)
        self.goals = dict(goals)
        self.objective = normalized_objective
        self.agents = tuple(sorted(starts))

        self.vertices: Set[Vertex] = set(self.graph)
        for neighbors in self.graph.values():
            self.vertices.update(neighbors)

        for vertex in self.vertices:
            self.graph.setdefault(vertex, [])

        for agent in self.agents:
            if self.starts[agent] not in self.vertices:
                raise ValueError(f"Start vertex of agent {agent} is not in graph")
            if self.goals[agent] not in self.vertices:
                raise ValueError(f"Goal vertex of agent {agent} is not in graph")

        self.reverse_graph = self._build_reverse_graph()
        self.distances_to_goal = {
            agent: self._compute_distances_to_goal(self.goals[agent]) for agent in self.agents
        }

    def solution_cost(self, paths: Dict[int, Path]) -> int:
        """Return the objective value of a complete set of agent paths."""
        if not paths:
            return 0

        if self.objective in {"sum_of_loss", "SOC"}:
            return sum(self.path_cost(agent, path) for agent, path in paths.items())

        return max(self.path_cost(agent, path) for agent, path in paths.items())

    def path_cost(self, agent: int, path: Path) -> int:
        """Evaluate a complete path under the selected objective."""
        if self.objective == "makespan":
            return len(path) - 1

        if self.objective == "SOC":
            # The planner stops at the first safe arrival. For externally padded
            # paths, ignore only the final run of waits at the goal.
            goal = self.goals[agent]
            arrival_time = len(path) - 1
            while arrival_time > 0 and path[arrival_time] == path[arrival_time - 1] == goal:
                arrival_time -= 1
            return arrival_time

        return sum(
            self.transition_cost(agent, path[time_step], path[time_step + 1])
            for time_step in range(len(path) - 1)
        )

    def transition_cost(
        self,
        agent: int,
        source: Vertex,
        target: Vertex,
    ) -> int:
        """Return the cost of one single-agent transition.

        SOC and makespan charge every step until the agent can stay at
        its goal permanently. SOL also waives waits at temporary goal visits.
        """
        if self.objective in {"SOC", "makespan"}:
            return 1

        goal = self.goals[agent]
        return 0 if source == goal and target == goal else 1

    def heuristic(self, agent: int, vertex: Vertex) -> int:
        """Return the exact obstacle-only distance from ``vertex`` to the goal."""
        return self.distances_to_goal[agent].get(vertex, 10**9)

    @staticmethod
    def timed_out(time_limit: Optional[float]) -> bool:
        """Return whether the optional shared runtime budget has expired."""
        return time_limit is not None and time.perf_counter() >= time_limit

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        """Build the reverse adjacency list used by backward BFS."""
        reverse_graph = {vertex: [] for vertex in self.vertices}

        for source, neighbors in self.graph.items():
            for target in neighbors:
                reverse_graph.setdefault(target, []).append(source)

        return reverse_graph

    def _compute_distances_to_goal(self, goal: Vertex) -> Dict[Vertex, int]:
        """Compute shortest-path distances by running BFS backward from ``goal``."""
        distances = {goal: 0}
        frontier = deque([goal])

        while frontier:
            vertex = frontier.popleft()

            for predecessor in self.reverse_graph.get(vertex, []):
                if predecessor not in distances:
                    distances[predecessor] = distances[vertex] + 1
                    frontier.append(predecessor)

        return distances


@dataclass
class RuntimeStats:
    """Collect per-solve counters and timings without controlling the search."""

    # High-level statistics.
    ct_expansions: int = 0
    generated: int = 0
    max_open_size: int = 0

    # Root and bypass trials account for all low-level searches.
    low_level_calls: int = 0
    low_level_expansions: int = 0
    low_level_time_sec: float = 0.0
    low_level_cache_hits: int = 0
    low_level_cache_misses: int = 0

    root_low_level_calls: int = 0
    root_low_level_expansions: int = 0
    root_low_level_time_sec: float = 0.0

    # Retained for benchmark compatibility. Splits reuse bypass trials.
    conflict_low_level_calls: int = 0
    conflict_low_level_expansions: int = 0
    conflict_low_level_time_sec: float = 0.0

    conflict_detection_calls: int = 0
    conflict_detection_time_sec: float = 0.0

    bypass_attempts: int = 0
    bypass_successes: int = 0
    bypass_dead_end_prunes: int = 0
    bypass_low_level_calls: int = 0
    bypass_low_level_expansions: int = 0
    bypass_low_level_time_sec: float = 0.0
    bypass_conflict_count_calls: int = 0
    bypass_conflict_count_time_sec: float = 0.0

    def record_generated(self, open_size):
        """Count each insertion and track peak frontier size."""
        self.generated += 1
        self.max_open_size = max(self.max_open_size, open_size)

    def record_expansion(self, elapsed):
        """Record a CT expansion and the time spent detecting its first conflict."""
        self.ct_expansions += 1
        self.conflict_detection_calls += 1
        self.conflict_detection_time_sec += elapsed

    def record_conflict_count(self, elapsed):
        """Measure the conflict counts used in bypass decisions."""
        self.bypass_conflict_count_calls += 1
        self.bypass_conflict_count_time_sec += elapsed

    def record_plan(self, phase, expansions, cache_hit, elapsed):
        """Attribute a planning request to root construction or a bypass trial."""
        self.low_level_calls += 1
        self.low_level_expansions += expansions
        self.low_level_time_sec += elapsed
        if cache_hit:
            self.low_level_cache_hits += 1
        else:
            self.low_level_cache_misses += 1

        # Splitting reuses trial paths, so the legacy conflict counters stay zero.
        if phase == "root":
            self.root_low_level_calls += 1
            self.root_low_level_expansions += expansions
            self.root_low_level_time_sec += elapsed
        else:
            self.bypass_low_level_calls += 1
            self.bypass_low_level_expansions += expansions
            self.bypass_low_level_time_sec += elapsed

    def as_dict(self, objective, agent_count, cache_entries):
        """Export a snapshot with the fields shared by CBS and CBS* benchmarks."""
        return {
            **vars(self),
            "objective": objective,
            "search_objective": objective,
            "reported_cost_objective": objective,
            "optimal_for": objective,
            "high_level_expansions": self.ct_expansions,
            "low_level_cache_entries": cache_entries,
            "total_expansions": self.ct_expansions + self.low_level_expansions,
            # Keep merge/loop fields at zero so benchmark aggregation can
            # consume CBS and CBS* statistics through the same schema.
            "merges": 0,
            "restarts": 0,
            "merge_policy": "disabled_early_bypass",
            "merge_opportunities": 0,
            "bypass_merge_deferrals": 0,
            "joint_low_level_calls": 0,
            "joint_low_level_expansions": 0,
            "joint_low_level_cache_hits": 0,
            "joint_low_level_cache_misses": 0,
            "uncached_joint_low_level_time_sec": 0.0,
            "merge_replan_successes": 0,
            "merge_replan_failures": 0,
            "merge_sizes": [],
            "max_meta_agent_size": 1 if agent_count else 0,
            "merge_low_level_calls": 0,
            "merge_low_level_expansions": 0,
            "merge_low_level_time_sec": 0.0,
            "loop_detection_calls": 0,
            "loop_detection_time_sec": 0.0,
        }


class SearchTimeout(Exception):
    """Signal that the shared solve budget expired."""


@dataclass(frozen=True)
class ConstraintIndex:
    """Constraints for one agent, indexed by time."""

    latest_time: int
    vertex: Dict[int, FrozenSet[Vertex]]
    edge: Dict[int, FrozenSet[Tuple[Vertex, Vertex]]]


@dataclass(frozen=True)
class CachedSearchResult:
    """Immutable cached low-level result; timeout results are never cached."""

    path: Optional[Path]
    status: str


@dataclass(frozen=True)
class Constraint:
    """Vertex or directed-edge constraint imposed on one agent."""

    kind: str  # "vertex" or "edge"
    agent: int
    time: int
    source: Vertex  # vertex for vertex constraints; source for edge constraints
    target: Optional[Vertex] = None  # target for edge constraints

    @staticmethod
    def vertex(agent: int, vertex: Vertex, time_step: int) -> "Constraint":
        """Create a constraint forbidding ``agent`` from vertex ``vertex`` at ``time_step``."""
        return Constraint(kind="vertex", agent=agent, time=time_step, source=vertex)

    @staticmethod
    def edge(agent: int, source: Vertex, target: Vertex, time_step: int) -> "Constraint":
        """Create a constraint forbidding traversal ``source -> target`` starting at ``time_step``."""
        return Constraint(kind="edge", agent=agent, time=time_step, source=source, target=target)


@dataclass(frozen=True)
class Conflict:
    """First detected vertex or edge-swap conflict between two agents."""

    kind: str  # "vertex" or "edge"
    first_agent: int
    second_agent: int
    time: int
    vertex: Optional[Vertex] = None
    first_source: Optional[Vertex] = None
    first_target: Optional[Vertex] = None
    second_source: Optional[Vertex] = None
    second_target: Optional[Vertex] = None


@dataclass
class CTNode:
    """Constraint-tree node containing constraints and single-agent paths."""

    constraints: FrozenSet[Constraint]
    paths: Dict[int, Path]
    cost: int
