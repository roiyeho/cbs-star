from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Hashable, List, Optional, Sequence, Set, Tuple

import heapq
import itertools
import time


Vertex = Hashable

# Constraint sets use frozenset because they are immutable search-node state
# and must be hashable for use in low-level cache keys.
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
    """Vertex or directed-edge constraint imposed on one agent."""

    kind: str          # "vertex" or "edge"
    agent: int
    time: int
    u: Vertex          # vertex for vertex constraints; source for edge constraints
    v: Optional[Vertex] = None  # target for edge constraints

    @staticmethod
    def vertex(agent: int, v: Vertex, t: int) -> "Constraint":
        """Create a constraint forbidding ``agent`` from vertex ``v`` at ``t``."""
        return Constraint(kind="vertex", agent=agent, time=t, u=v)

    @staticmethod
    def edge(agent: int, u: Vertex, v: Vertex, t: int) -> "Constraint":
        """Create a constraint forbidding traversal ``u -> v`` starting at ``t``."""
        return Constraint(kind="edge", agent=agent, time=t, u=u, v=v)


@dataclass(frozen=True)
class Conflict:
    """First detected vertex or edge-swap conflict between two agents."""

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
    """Constraint-tree node containing constraints and single-agent paths."""

    constraints: FrozenSet[Constraint]
    paths: Dict[int, Path]
    cost: int


class CBS:
    """Optimized CBS with helpful bypassing, based on cbs_optimized.py.

    For the ``sum_of_loss`` objective, every transition costs one except a
    goal-to-goal wait, which costs zero even if the agent later leaves its goal.
    The low-level search and CT ordering both use this transition-based cost.

    Ordinary conflict splitting adds one constraint to one agent. Before
    splitting, try an equal-cost alternative path with fewer conflicts;
    accept it under the original constraints. Merging is never performed. Joint operator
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
        """Initialize the MAPF instance and precompute goal-distance tables."""
        if set(starts) != set(goals):
            raise ValueError("starts and goals must contain the same agents")

        # Normalize harmless spelling variants at the API boundary, while
        # rejecting SOC because it is not the transition-based objective used
        # by this implementation.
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

        # Copy the graph and remove duplicate outgoing edges without changing
        # their original order, which keeps tie-breaking deterministic.
        self.graph = {
            vertex: list(dict.fromkeys(neighbors))
            for vertex, neighbors in graph.items()
        }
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
        """Return whether the optional absolute performance-counter deadline passed."""
        return deadline is not None and time.perf_counter() >= deadline

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        """Build the reverse adjacency list used by backward BFS."""
        reverse = {vertex: [] for vertex in self.vertices}

        for source, neighbors in self.graph.items():
            for target in neighbors:
                reverse.setdefault(target, []).append(source)

        return reverse

    def _compute_distances_to_goal(self, goal: Vertex) -> Dict[Vertex, int]:
        """Compute shortest-path distances by running BFS backward from ``goal``."""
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
        """Return the exact obstacle-only distance from ``vertex`` to the goal."""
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
        """Return the accumulated transition cost of one single-agent path."""
        if self.objective == "makespan":
            return len(path) - 1

        return sum(
            self.transition_cost(agent, path[t], path[t + 1])
            for t in range(len(path) - 1)
        )

    def solution_cost(self, paths: Dict[int, Path]) -> int:
        """Return the objective value of a complete set of agent paths."""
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
        """Return a path location, extending the path by waiting at its end."""
        return path[t] if t < len(path) else path[-1]

    # ------------------------------------------------------------------
    # Indexed constraints
    # ------------------------------------------------------------------

    @staticmethod
    def _relevant_constraints(
        agent: int,
        constraints: FrozenSet[Constraint],
    ) -> FrozenSet[Constraint]:
        """Return only constraints that can affect ``agent``."""
        return frozenset(c for c in constraints if c.agent == agent)

    @staticmethod
    def _compile_constraints(
        agent: int,
        constraints: FrozenSet[Constraint],
    ) -> _ConstraintIndex:
        """Index one agent's vertex and edge constraints by timestep."""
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

        # Freeze the indexed buckets so the compiled representation cannot be
        # modified accidentally after it is handed to the low-level search.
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
        """Return whether the agent may wait at ``vertex`` forever from ``t``."""
        # Waiting traverses no directed edge, so only future vertex constraints
        # can invalidate an otherwise terminal goal configuration.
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
        """Return whether ``agent`` can remain at ``vertex`` from time ``t``."""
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
        """Return whether ``source -> target`` violates an agent constraint."""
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
        """Reconstruct a path from parent links over time-expanded states."""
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
        """Reconstruct a path from parent links over timeless vertices."""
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
        """Find a shortest path in the timeless single-agent graph.

        Returns ``(path, expansions, status)``, where status is ``"success"``,
        ``"fail"``, or ``"timeout"``.
        """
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

            # A vertex may have been inserted before a cheaper route to the
            # same vertex was found; discard that stale heap entry.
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
        """Run constrained time-expanded A* with a timeless suffix search.

        Once all temporal constraints have expired, the remaining problem is
        solved in the finite timeless graph. Returns ``(path, expansions,
        status)``, where status is ``"success"``, ``"fail"``, or ``"timeout"``.
        """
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

            # Best-g suppression occurs before insertion, but a better route
            # may still make an older heap entry stale before it is popped.
            if g != best_g.get(state):
                continue

            # A completed prefix-plus-suffix candidate is optimal once no OPEN
            # node has an f-value below its cost.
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
                # No future constraint can distinguish later copies of the same
                # vertex, so finish in the finite timeless graph rather than
                # extending the unbounded time-expanded state space.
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

                    # The suffix begins at the prefix's final vertex; omit its
                    # first element to avoid duplicating that configuration.
                    candidate = prefix + suffix[1:]
                    candidate_cost = g + self.path_cost(agent, suffix)

                    if candidate_cost < best_cost:
                        best_path = candidate
                        best_cost = candidate_cost

                continue

            # Waiting is added explicitly. dict.fromkeys also removes a
            # duplicate if the input graph already contains a self-loop.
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
        """Run or retrieve a low-level search and report whether it hit cache."""
        # Other agents' constraints cannot affect this search, so excluding them
        # makes equivalent CT nodes share the same immutable cache key.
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

        # A timeout depends on the remaining wall-clock budget and is not a
        # reusable statement about feasibility, so timeout results are excluded.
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
        """Run cached constrained low-level search for one agent."""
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
        """Return the earliest vertex or edge-swap conflict in ``paths``.

        Per timestep, hash maps index occupied vertices and directed moves, so
        conflict detection takes O(Tn) rather than comparing every agent pair.
        """
        final_time = max(
            (len(path) - 1 for path in paths.values()),
            default=0,
        )

        for t in range(final_time + 1):
            # Map each occupied vertex to the first agent seen there. Because
            # agents are scanned in sorted order, ties remain deterministic.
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

            # Record directed moves and detect a swap by looking up the
            # reverse edge, avoiding an O(n^2) pairwise scan.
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
        """Create the branch constraint for ``agent`` from ``conflict``."""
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

    def count_conflicts(
        self,
        paths: Dict[int, Path],
        deadline: Optional[float] = None,
        stop_at: Optional[int] = None,
    ) -> int:
        """Count pairwise vertex/swap events, extending shorter paths at goals.

        Stop early if a candidate cannot improve the parent conflict count.
        """
        last_time = max((len(path) - 1 for path in paths.values()), default=0)
        total = 0
        for t in range(last_time + 1):
            if self.timed_out(deadline):
                raise TimeoutError("Bypass conflict counting timed out")
            occupied: Dict[Vertex, int] = {}
            moves: Dict[Tuple[Vertex, Vertex], int] = {}
            for agent in self.agents:
                source = self.loc(paths[agent], t)
                total += occupied.get(source, 0)
                occupied[source] = occupied.get(source, 0) + 1
                if t < last_time:
                    target = self.loc(paths[agent], t + 1)
                    if source != target:
                        total += moves.get((target, source), 0)
                        move = (source, target)
                        moves[move] = moves.get(move, 0) + 1
                if stop_at is not None and total >= stop_at:
                    return total
        return total

    def solve(self, verbose: bool = False):
        """Run CBS and return ``(solution, statistics)``.

        ``ct_expansions`` counts high-level constraint-tree nodes, whereas
        ``low_level_expansions`` counts states expanded by all single-agent
        searches. ``total_expansions`` is their sum, but the separate values
        remain more informative because the two expansion types have different
        computational costs.
        """
        deadline = (
            time.perf_counter() + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )

        # Cache entries are valid only for this graph, starts, goals, and
        # objective; clear them so each solve call has independent statistics.
        self._low_level_cache.clear()

        # High-level statistics.
        ct_expansions = 0
        generated = 0

        # Low-level statistics, including a root/conflict phase breakdown.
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

        bypass_attempts = 0
        bypass_successes = 0
        bypass_dead_end_prunes = 0
        bypass_low_level_calls = 0
        bypass_low_level_expansions = 0
        bypass_low_level_time_sec = 0.0
        bypass_conflict_count_calls = 0
        bypass_conflict_count_time_sec = 0.0

        max_open_size = 0
        log: List[str] = []
        final_cost: Optional[int] = None

        def run_low_level(
            agent: int,
            constraints: FrozenSet[Constraint],
            phase: str,
        ) -> Tuple[Optional[Path], str]:
            """Run and instrument one cached low-level search."""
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
            nonlocal bypass_low_level_calls
            nonlocal bypass_low_level_expansions
            nonlocal bypass_low_level_time_sec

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
            elif phase == "bypass":
                bypass_low_level_calls += 1
                bypass_low_level_expansions += expansions
                bypass_low_level_time_sec += elapsed
            else:
                raise ValueError(f"Unknown low-level phase: {phase}")

            return path, status

        def counted_conflicts(paths, stop_at=None):
            nonlocal bypass_conflict_count_calls, bypass_conflict_count_time_sec
            started = time.perf_counter()
            bypass_conflict_count_calls += 1
            try:
                return self.count_conflicts(paths, deadline, stop_at)
            finally:
                bypass_conflict_count_time_sec += time.perf_counter() - started

        def make_info(status: str) -> Dict[str, object]:
            """Build one consistent statistics dictionary for every exit."""
            return {
                "status": status,
                "objective": self.objective,
                "search_objective": self.objective,
                "reported_cost_objective": self.objective,
                "optimal_for": self.objective,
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
                # Keep merge/loop fields at zero so benchmark aggregation can
                # consume CBS and CBS* statistics through the same schema.
                "merges": 0,
                "restarts": 0,
                "merge_policy": "disabled_early_bypass",
                "bypass_attempts": bypass_attempts,
                "bypass_successes": bypass_successes,
                "bypass_dead_end_prunes": bypass_dead_end_prunes,
                "bypass_low_level_calls": bypass_low_level_calls,
                "bypass_low_level_expansions": bypass_low_level_expansions,
                "bypass_low_level_time_sec": bypass_low_level_time_sec,
                "bypass_conflict_count_calls": bypass_conflict_count_calls,
                "bypass_conflict_count_time_sec": bypass_conflict_count_time_sec,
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

            path, status = run_low_level(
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

            # Match CBS* early bypass: try the two ordinary split constraints
            # in conflict-agent order. Accept the first equal per-agent cost
            # path that strictly decreases the total number of conflicts.
            # The trial constraint is NOT kept on a successful bypass.
            bypass_attempts += 1
            try:
                old_conflicts = counted_conflicts(node.paths)
            except TimeoutError:
                return None, make_info("timeout")
            bypassed = False
            failed_children = 0
            for agent in (conflict.a1, conflict.a2):
                if self.timed_out(deadline):
                    return None, make_info("timeout")
                constraint = self.constraint_from_conflict(conflict, agent)
                alternative, status = run_low_level(
                    agent, node.constraints | {constraint}, "bypass"
                )
                if status == "timeout":
                    return None, make_info("timeout")
                if alternative is None:
                    failed_children += 1
                    continue
                if self.path_cost(agent, alternative) != self.path_cost(agent, node.paths[agent]):
                    continue
                candidate = dict(node.paths)
                candidate[agent] = alternative
                try:
                    new_conflicts = counted_conflicts(candidate, old_conflicts)
                except TimeoutError:
                    return None, make_info("timeout")
                if new_conflicts >= old_conflicts:
                    continue
                repaired = CTNode(
                    constraints=node.constraints, paths=candidate, cost=node.cost
                )
                # Process this replacement before other equal-cost nodes,
                # exactly as in the current CBS* implementation.
                heapq.heappush(open_list, (repaired.cost, -next(counter), repaired))
                generated += 1
                max_open_size = max(max_open_size, len(open_list))
                bypass_successes += 1
                bypassed = True
                if verbose:
                    log.append(
                        f"  helpful bypass: agent={agent}, "
                        f"conflicts={old_conflicts}->{new_conflicts}; "
                        f"keep |C|={len(node.constraints)}"
                    )
                break
            if bypassed:
                continue
            if failed_children == 2:
                bypass_dead_end_prunes += 1
                if verbose:
                    log.append("  both bypass trial children infeasible; prune CT branch")
                continue
            if self.timed_out(deadline):
                return None, make_info("timeout")

            # Standard CBS creates one child per conflicting agent, adding a
            # prohibiting constraint and replanning only that agent.
            for agent in (conflict.a1, conflict.a2):
                if self.timed_out(deadline):
                    return None, make_info("timeout")

                new_constraint = self.constraint_from_conflict(
                    conflict,
                    agent,
                )

                if new_constraint in node.constraints:
                    continue

                child_constraints = node.constraints | {new_constraint}

                new_path, status = run_low_level(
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
