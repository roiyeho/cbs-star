from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Hashable, List, Optional, Sequence, Set, Tuple

import heapq
import itertools
import time


Vertex = Hashable
Path = Tuple[Vertex, ...]


@dataclass(frozen=True)
class _ConstraintIndex:
    """Constraints for one agent, indexed by time."""

    latest_time: int
    vertex: Dict[int, FrozenSet[Vertex]]
    edge: Dict[int, FrozenSet[Tuple[Vertex, Vertex]]]


@dataclass(frozen=True)
class _CachedLowLevelResult:
    """Immutable cached low-level result; timeout results are never cached."""

    path: Optional[Path]
    status: str


@dataclass(frozen=True)
class Constraint:
    kind: str          # "vertex" or "edge"
    agent: int
    time: int
    u: Vertex
    v: Optional[Vertex] = None

    @staticmethod
    def vertex(agent: int, v: Vertex, t: int) -> "Constraint":
        return Constraint(kind="vertex", agent=agent, time=t, u=v)

    @staticmethod
    def edge(agent: int, u: Vertex, v: Vertex, t: int) -> "Constraint":
        return Constraint(kind="edge", agent=agent, time=t, u=u, v=v)


@dataclass(frozen=True)
class Conflict:
    kind: str          # "vertex" or "edge"
    a1: int
    a2: int
    time: int
    vertex: Optional[Vertex] = None
    u1: Optional[Vertex] = None
    v1: Optional[Vertex] = None
    u2: Optional[Vertex] = None
    v2: Optional[Vertex] = None


@dataclass
class CTNode:
    constraints: FrozenSet[Constraint]
    paths: Dict[int, Path]
    cost: int


class CBS:
    """Standard Conflict-Based Search with implementation-level optimizations.

    For the ``sum_of_loss`` objective, every transition costs one except a
    goal-to-goal wait, which costs zero even if the agent later leaves its goal.
    The low-level search and CT ordering both use this transition-based cost.

    This remains standard CBS: every CT child adds one constraint to one agent,
    and the low-level search replans only that single agent. Joint operator
    decomposition is therefore not applicable because the low-level state is a
    single vertex rather than a Cartesian product of agent moves.

    The optimizations shared with the optimized CBS* implementation are:
      * constraints compiled once per low-level call;
      * a finite timeless A* suffix after temporal constraints expire;
      * low-level result caching by agent and relevant constraints;
      * best-g suppression before OPEN insertion;
      * O(Tn) indexed conflict detection;
      * one absolute deadline propagated through all searches; and
      * matching phase-specific timing and expansion statistics.
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "sum_of_loss",
        max_runtime_sec: Optional[float] = None,
    ):
        if set(starts) != set(goals):
            raise ValueError("starts and goals must contain the same agents")

        objective_key = (
            objective.strip().lower().replace("-", "_").replace(" ", "_")
        )
        if objective_key in {"sum_of_loss", "sol", "loss"}:
            normalized_objective = "sum_of_loss"
        elif objective_key == "makespan":
            normalized_objective = "makespan"
        elif objective_key in {"soc", "sum_of_costs", "sum_of_cost"}:
            raise ValueError(
                "SOC/sum_of_costs is a different objective and is not "
                "implemented by this CBS adapter; use objective="
                "'sum_of_loss'."
            )
        else:
            raise ValueError(
                "Unknown objective "
                f"{objective!r}; expected 'sum_of_loss' or 'makespan'."
            )

        self.graph = {v: list(dict.fromkeys(nbrs)) for v, nbrs in graph.items()}
        self.starts = dict(starts)
        self.goals = dict(goals)
        self.objective = normalized_objective
        self.max_runtime_sec = max_runtime_sec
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
        self.dist_to_goal = {
            agent: self._compute_distances_to_goal(self.goals[agent])
            for agent in self.agents
        }

        self._low_level_cache: Dict[
            Tuple[int, FrozenSet[Constraint]],
            _CachedLowLevelResult,
        ] = {}

    # ------------------------------------------------------------------
    # Graph and objective helpers
    # ------------------------------------------------------------------

    @staticmethod
    def timed_out(deadline: Optional[float]) -> bool:
        return deadline is not None and time.perf_counter() >= deadline

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        reverse = {vertex: [] for vertex in self.vertices}

        for source, neighbors in self.graph.items():
            for target in neighbors:
                reverse.setdefault(target, []).append(source)

        return reverse

    def _compute_distances_to_goal(self, goal: Vertex) -> Dict[Vertex, int]:
        dist = {goal: 0}
        queue = deque([goal])

        while queue:
            vertex = queue.popleft()

            for predecessor in self.reverse_graph.get(vertex, []):
                if predecessor not in dist:
                    dist[predecessor] = dist[vertex] + 1
                    queue.append(predecessor)

        return dist

    def heuristic(self, agent: int, vertex: Vertex) -> int:
        return self.dist_to_goal[agent].get(vertex, 10**9)

    def transition_cost(
        self,
        agent: int,
        source: Vertex,
        target: Vertex,
    ) -> int:
        """Return the cost of one single-agent transition.

        Under sum-of-loss, a goal-to-goal wait costs zero; every other
        transition costs one. Makespan uses unit transition costs.
        """
        if self.objective == "makespan":
            return 1

        goal = self.goals[agent]
        return 0 if source == goal and target == goal else 1

    def path_cost(self, agent: int, path: Path) -> int:
        if self.objective == "makespan":
            return len(path) - 1

        return sum(
            self.transition_cost(agent, path[t], path[t + 1])
            for t in range(len(path) - 1)
        )

    def solution_cost(self, paths: Dict[int, Path]) -> int:
        if not paths:
            return 0

        if self.objective == "sum_of_loss":
            return sum(
                self.path_cost(agent, path)
                for agent, path in paths.items()
            )

        return max(
            self.path_cost(agent, path)
            for agent, path in paths.items()
        )

    @staticmethod
    def loc(path: Sequence[Vertex], t: int) -> Vertex:
        return path[t] if t < len(path) else path[-1]

    # ------------------------------------------------------------------
    # Indexed constraints
    # ------------------------------------------------------------------

    @staticmethod
    def _relevant_constraints(
        agent: int,
        constraints: FrozenSet[Constraint],
    ) -> FrozenSet[Constraint]:
        return frozenset(c for c in constraints if c.agent == agent)

    @staticmethod
    def _compile_constraints(
        agent: int,
        constraints: FrozenSet[Constraint],
    ) -> _ConstraintIndex:
        vertex: Dict[int, Set[Vertex]] = {}
        edge: Dict[int, Set[Tuple[Vertex, Vertex]]] = {}
        latest_time = -1

        for constraint in constraints:
            if constraint.agent != agent:
                continue

            latest_time = max(latest_time, constraint.time)

            if constraint.kind == "vertex":
                vertex.setdefault(constraint.time, set()).add(constraint.u)
            elif constraint.kind == "edge":
                if constraint.v is None:
                    raise ValueError("Edge constraint is missing its target")
                edge.setdefault(constraint.time, set()).add(
                    (constraint.u, constraint.v)
                )
            else:
                raise ValueError(f"Unknown constraint kind: {constraint.kind}")

        return _ConstraintIndex(
            latest_time=latest_time,
            vertex={
                time_step: frozenset(vertices)
                for time_step, vertices in vertex.items()
            },
            edge={
                time_step: frozenset(edges)
                for time_step, edges in edge.items()
            },
        )

    @staticmethod
    def _safe_terminal_indexed(
        vertex: Vertex,
        t: int,
        index: _ConstraintIndex,
    ) -> bool:
        for constrained_time, vertices in index.vertex.items():
            if constrained_time >= t and vertex in vertices:
                return False
        return True

    def safe_terminal(
        self,
        agent: int,
        vertex: Vertex,
        t: int,
        constraints: FrozenSet[Constraint],
    ) -> bool:
        return self._safe_terminal_indexed(
            vertex,
            t,
            self._compile_constraints(agent, constraints),
        )

    def violates_constraint(
        self,
        agent: int,
        source: Vertex,
        target: Vertex,
        t: int,
        constraints: FrozenSet[Constraint],
    ) -> bool:
        """Compatibility wrapper for checking one transition."""
        index = self._compile_constraints(agent, constraints)
        return (
            target in index.vertex.get(t + 1, frozenset())
            or (source, target) in index.edge.get(t, frozenset())
        )

    # ------------------------------------------------------------------
    # Low-level search
    # ------------------------------------------------------------------

    @staticmethod
    def _reconstruct_timed_path(
        parent: Dict[
            Tuple[Vertex, int],
            Optional[Tuple[Vertex, int]],
        ],
        state: Tuple[Vertex, int],
    ) -> Path:
        path: List[Vertex] = []
        current: Optional[Tuple[Vertex, int]] = state

        while current is not None:
            path.append(current[0])
            current = parent[current]

        path.reverse()
        return tuple(path)

    @staticmethod
    def _reconstruct_timeless_path(
        parent: Dict[Vertex, Optional[Vertex]],
        vertex: Vertex,
    ) -> Path:
        path: List[Vertex] = []
        current: Optional[Vertex] = vertex

        while current is not None:
            path.append(current)
            current = parent[current]

        path.reverse()
        return tuple(path)

    def shortest_path_no_time(
        self,
        agent: int,
        start: Vertex,
        goal: Vertex,
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[Path], int, str]:
        """A* in the finite graph after all temporal constraints expire."""
        h_start = self.heuristic(agent, start)
        if h_start >= 10**9:
            return None, 0, "fail"

        counter = itertools.count()
        open_list = [(h_start, h_start, 0, next(counter), start)]
        best_g = {start: 0}
        parent: Dict[Vertex, Optional[Vertex]] = {start: None}
        expansions = 0

        while open_list:
            if self.timed_out(deadline):
                return None, expansions, "timeout"

            _f, _h, g, _tie, vertex = heapq.heappop(open_list)

            if g != best_g.get(vertex):
                continue

            expansions += 1

            if vertex == goal:
                return (
                    self._reconstruct_timeless_path(parent, vertex),
                    expansions,
                    "success",
                )

            for target in self.graph.get(vertex, ()):
                new_g = g + self.transition_cost(agent, vertex, target)

                if new_g >= best_g.get(target, 10**18):
                    continue

                h = self.heuristic(agent, target)
                if h >= 10**9:
                    continue

                best_g[target] = new_g
                parent[target] = vertex
                heapq.heappush(
                    open_list,
                    (new_g + h, h, new_g, next(counter), target),
                )

        return None, expansions, "fail"

    def _low_level_search_uncached(
        self,
        agent: int,
        constraints: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[Path], int, str]:
        """Time-expanded A* followed by a finite timeless suffix A*."""
        start = self.starts[agent]
        goal = self.goals[agent]
        h_start = self.heuristic(agent, start)

        if h_start >= 10**9:
            return None, 0, "fail"

        index = self._compile_constraints(agent, constraints)

        if start in index.vertex.get(0, frozenset()):
            return None, 0, "fail"

        start_state = (start, 0)
        counter = itertools.count()
        open_list = [
            (h_start, h_start, 0, next(counter), start, 0)
        ]

        best_g: Dict[Tuple[Vertex, int], int] = {start_state: 0}
        parent: Dict[
            Tuple[Vertex, int],
            Optional[Tuple[Vertex, int]],
        ] = {start_state: None}

        best_path: Optional[Path] = None
        best_cost = 10**18
        expansions = 0

        while open_list:
            if self.timed_out(deadline):
                return None, expansions, "timeout"

            f, _h, g, _tie, vertex, t = heapq.heappop(open_list)
            state = (vertex, t)

            if g != best_g.get(state):
                continue

            if best_path is not None and best_cost <= f:
                return best_path, expansions, "success"

            expansions += 1

            if (
                vertex == goal
                and self._safe_terminal_indexed(vertex, t, index)
            ):
                return (
                    self._reconstruct_timed_path(parent, state),
                    expansions,
                    "success",
                )

            if index.latest_time < t:
                suffix, suffix_expansions, suffix_status = (
                    self.shortest_path_no_time(
                        agent,
                        vertex,
                        goal,
                        deadline,
                    )
                )
                expansions += suffix_expansions

                if suffix_status == "timeout":
                    return None, expansions, "timeout"

                if suffix is not None:
                    prefix = self._reconstruct_timed_path(parent, state)
                    candidate = prefix + suffix[1:]
                    candidate_cost = g + self.path_cost(agent, suffix)

                    if candidate_cost < best_cost:
                        best_path = candidate
                        best_cost = candidate_cost

                continue

            choices = tuple(
                dict.fromkeys((vertex, *self.graph.get(vertex, ())))
            )

            for target in choices:
                if self.timed_out(deadline):
                    return None, expansions, "timeout"

                if target in index.vertex.get(t + 1, frozenset()):
                    continue

                if (vertex, target) in index.edge.get(t, frozenset()):
                    continue

                next_state = (target, t + 1)
                new_g = g + self.transition_cost(agent, vertex, target)

                if new_g >= best_g.get(next_state, 10**18):
                    continue

                h = self.heuristic(agent, target)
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
                        next(counter),
                        target,
                        t + 1,
                    ),
                )

        if best_path is not None:
            return best_path, expansions, "success"

        return None, expansions, "fail"

    def _low_level_with_cache(
        self,
        agent: int,
        constraints: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[Path], int, str, bool]:
        relevant = self._relevant_constraints(agent, constraints)
        key = (agent, relevant)
        cached = self._low_level_cache.get(key)

        if cached is not None:
            return cached.path, 0, cached.status, True

        path, expansions, status = self._low_level_search_uncached(
            agent,
            relevant,
            deadline,
        )

        if status != "timeout":
            self._low_level_cache[key] = _CachedLowLevelResult(
                path=path,
                status=status,
            )

        return path, expansions, status, False

    def low_level_search(
        self,
        agent: int,
        constraints: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[Path], int, str]:
        path, expansions, status, _cache_hit = self._low_level_with_cache(
            agent,
            constraints,
            deadline,
        )
        return path, expansions, status

    # ------------------------------------------------------------------
    # Linear conflict detection
    # ------------------------------------------------------------------

    def find_first_conflict(
        self,
        paths: Dict[int, Path],
    ) -> Optional[Conflict]:
        """Return the earliest conflict using O(Tn) indexed scans."""
        final_time = max(
            (len(path) - 1 for path in paths.values()),
            default=0,
        )

        for t in range(final_time + 1):
            first_at_vertex: Dict[Vertex, int] = {}
            best_vertex_pair: Optional[Tuple[int, int, Vertex]] = None

            for agent in self.agents:
                vertex = self.loc(paths[agent], t)
                first = first_at_vertex.get(vertex)

                if first is None:
                    first_at_vertex[vertex] = agent
                    continue

                candidate = (first, agent, vertex)
                if (
                    best_vertex_pair is None
                    or candidate[:2] < best_vertex_pair[:2]
                ):
                    best_vertex_pair = candidate

            if best_vertex_pair is not None:
                a1, a2, vertex = best_vertex_pair
                return Conflict(
                    kind="vertex",
                    a1=a1,
                    a2=a2,
                    time=t,
                    vertex=vertex,
                )

            if t == final_time:
                continue

            traversed: Dict[Tuple[Vertex, Vertex], int] = {}
            best_edge: Optional[
                Tuple[int, int, Vertex, Vertex, Vertex, Vertex]
            ] = None

            for agent in self.agents:
                source = self.loc(paths[agent], t)
                target = self.loc(paths[agent], t + 1)

                if source == target:
                    continue

                other = traversed.get((target, source))
                if other is not None:
                    if other < agent:
                        candidate = (
                            other,
                            agent,
                            target,
                            source,
                            source,
                            target,
                        )
                    else:
                        candidate = (
                            agent,
                            other,
                            source,
                            target,
                            target,
                            source,
                        )

                    if best_edge is None or candidate[:2] < best_edge[:2]:
                        best_edge = candidate

                traversed[(source, target)] = agent

            if best_edge is not None:
                a1, a2, u1, v1, u2, v2 = best_edge
                return Conflict(
                    kind="edge",
                    a1=a1,
                    a2=a2,
                    time=t,
                    u1=u1,
                    v1=v1,
                    u2=u2,
                    v2=v2,
                )

        return None

    @staticmethod
    def constraint_from_conflict(
        conflict: Conflict,
        agent: int,
    ) -> Constraint:
        if conflict.kind == "vertex":
            return Constraint.vertex(
                agent,
                conflict.vertex,
                conflict.time,
            )

        if conflict.kind == "edge":
            if agent == conflict.a1:
                return Constraint.edge(
                    agent,
                    conflict.u1,
                    conflict.v1,
                    conflict.time,
                )

            if agent == conflict.a2:
                return Constraint.edge(
                    agent,
                    conflict.u2,
                    conflict.v2,
                    conflict.time,
                )

        raise ValueError("Agent is not involved in the conflict")

    # ------------------------------------------------------------------
    # High-level CBS
    # ------------------------------------------------------------------

    def solve(self, verbose: bool = False):
        deadline = (
            time.perf_counter() + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )

        self._low_level_cache.clear()

        ct_expansions = 0
        generated = 0

        low_level_calls = 0
        low_level_expansions = 0
        low_level_time_sec = 0.0
        low_level_cache_hits = 0
        low_level_cache_misses = 0

        root_low_level_calls = 0
        root_low_level_expansions = 0
        root_low_level_time_sec = 0.0

        conflict_low_level_calls = 0
        conflict_low_level_expansions = 0
        conflict_low_level_time_sec = 0.0

        conflict_detection_calls = 0
        conflict_detection_time_sec = 0.0

        max_open_size = 0
        log: List[str] = []
        final_cost: Optional[int] = None

        def run_low_level(
            agent: int,
            constraints: FrozenSet[Constraint],
            phase: str,
        ) -> Tuple[Optional[Path], int, str]:
            nonlocal low_level_calls
            nonlocal low_level_expansions
            nonlocal low_level_time_sec
            nonlocal low_level_cache_hits
            nonlocal low_level_cache_misses
            nonlocal root_low_level_calls
            nonlocal root_low_level_expansions
            nonlocal root_low_level_time_sec
            nonlocal conflict_low_level_calls
            nonlocal conflict_low_level_expansions
            nonlocal conflict_low_level_time_sec

            started = time.perf_counter()
            path, expansions, status, cache_hit = self._low_level_with_cache(
                agent,
                constraints,
                deadline,
            )
            elapsed = time.perf_counter() - started

            low_level_calls += 1
            low_level_expansions += expansions
            low_level_time_sec += elapsed

            if cache_hit:
                low_level_cache_hits += 1
            else:
                low_level_cache_misses += 1

            if phase == "root":
                root_low_level_calls += 1
                root_low_level_expansions += expansions
                root_low_level_time_sec += elapsed
            elif phase == "conflict":
                conflict_low_level_calls += 1
                conflict_low_level_expansions += expansions
                conflict_low_level_time_sec += elapsed
            else:
                raise ValueError(f"Unknown low-level phase: {phase}")

            return path, expansions, status

        def make_info(status: str) -> Dict[str, object]:
            return {
                "status": status,
                "objective": (
                    "sum_of_loss"
                    if self.objective == "sum_of_loss"
                    else "makespan"
                ),
                "search_objective": (
                    "sum_of_loss"
                    if self.objective == "sum_of_loss"
                    else "makespan"
                ),
                "reported_cost_objective": (
                    "sum_of_loss"
                    if self.objective == "sum_of_loss"
                    else "makespan"
                ),
                "optimal_for": (
                    "sum_of_loss"
                    if self.objective == "sum_of_loss"
                    else "makespan"
                ),
                "ct_expansions": ct_expansions,
                "high_level_expansions": ct_expansions,
                "generated": generated,
                "low_level_calls": low_level_calls,
                "low_level_expansions": low_level_expansions,
                "low_level_time_sec": low_level_time_sec,
                "low_level_cache_hits": low_level_cache_hits,
                "low_level_cache_misses": low_level_cache_misses,
                "low_level_cache_entries": len(self._low_level_cache),
                "root_low_level_calls": root_low_level_calls,
                "root_low_level_expansions": root_low_level_expansions,
                "root_low_level_time_sec": root_low_level_time_sec,
                "conflict_low_level_calls": conflict_low_level_calls,
                "conflict_low_level_expansions": (
                    conflict_low_level_expansions
                ),
                "conflict_low_level_time_sec": conflict_low_level_time_sec,
                "conflict_detection_calls": conflict_detection_calls,
                "conflict_detection_time_sec": conflict_detection_time_sec,
                "total_expansions": ct_expansions + low_level_expansions,
                "max_open_size": max_open_size,
                "merges": 0,
                "merge_replan_successes": 0,
                "merge_replan_failures": 0,
                "merge_sizes": [],
                "max_meta_agent_size": 1 if self.agents else 0,
                "merge_low_level_calls": 0,
                "merge_low_level_expansions": 0,
                "merge_low_level_time_sec": 0.0,
                "loop_detection_calls": 0,
                "loop_detection_time_sec": 0.0,
                "optimal": status in {
                    "solution",
                    "no_solution",
                    "no_solution_at_root",
                },
                "final_cost": final_cost,
                "sum_of_loss_cost": (
                    final_cost if self.objective == "sum_of_loss" else None
                ),
                "log": log,
            }

        root_constraints: FrozenSet[Constraint] = frozenset()
        root_paths: Dict[int, Path] = {}

        for agent in self.agents:
            if self.timed_out(deadline):
                return None, make_info("timeout")

            path, _expansions, status = run_low_level(
                agent,
                root_constraints,
                "root",
            )

            if status == "timeout":
                return None, make_info("timeout")

            if path is None:
                return None, make_info("no_solution_at_root")

            root_paths[agent] = path

        root = CTNode(
            constraints=root_constraints,
            paths=root_paths,
            cost=self.solution_cost(root_paths),
        )

        counter = itertools.count()
        open_list: List[Tuple[int, int, CTNode]] = []
        heapq.heappush(
            open_list,
            (root.cost, next(counter), root),
        )
        generated = 1
        max_open_size = 1

        while open_list:
            if self.timed_out(deadline):
                return None, make_info("timeout")

            _cost, _tie, node = heapq.heappop(open_list)
            ct_expansions += 1

            detection_started = time.perf_counter()
            conflict_detection_calls += 1
            conflict = self.find_first_conflict(node.paths)
            conflict_detection_time_sec += (
                time.perf_counter() - detection_started
            )

            if verbose:
                log.append(
                    f"Expand CT node {ct_expansions}: "
                    f"cost={node.cost}, "
                    f"constraints={len(node.constraints)}, "
                    f"conflict={conflict}"
                )

            if conflict is None:
                final_cost = node.cost
                return node.paths, make_info("solution")

            for agent in (conflict.a1, conflict.a2):
                if self.timed_out(deadline):
                    return None, make_info("timeout")

                new_constraint = self.constraint_from_conflict(
                    conflict,
                    agent,
                )

                if new_constraint in node.constraints:
                    continue

                child_constraints = frozenset(
                    set(node.constraints) | {new_constraint}
                )

                new_path, _expansions, status = run_low_level(
                    agent,
                    child_constraints,
                    "conflict",
                )

                if status == "timeout":
                    return None, make_info("timeout")

                if new_path is None:
                    if verbose:
                        log.append(
                            f"  child for agent {agent}: pruned"
                        )
                    continue

                old_path = node.paths[agent]
                child_paths = dict(node.paths)
                child_paths[agent] = new_path

                # Sum-of-loss is additive across agents, so replacing one
                # path permits an incremental CT-cost update. For makespan,
                # the maximum may be attained by another agent, so the full
                # solution cost is recomputed.
                child_cost = (
                    node.cost
                    - self.path_cost(agent, old_path)
                    + self.path_cost(agent, new_path)
                    if self.objective == "sum_of_loss"
                    else self.solution_cost(child_paths)
                )

                child = CTNode(
                    constraints=child_constraints,
                    paths=child_paths,
                    cost=child_cost,
                )

                heapq.heappush(
                    open_list,
                    (child.cost, next(counter), child),
                )
                generated += 1
                max_open_size = max(max_open_size, len(open_list))

        return None, make_info("no_solution")
