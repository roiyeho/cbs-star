from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Hashable, Iterator, List, Optional, Sequence, Set, Tuple

import heapq
import itertools
import time
from bisect import bisect_right


Vertex = Hashable
MetaAgent = FrozenSet[int]
JointConfig = Tuple[Vertex, ...]
JointPath = List[JointConfig]


class _SearchTimeout(Exception):
    """Raised internally when a deadline expires during successor generation."""


@dataclass(frozen=True)
class _ConstraintIndex:
    """Constraints relevant to one meta-agent, indexed by local agent and time."""

    latest_time: int
    vertex: Dict[Tuple[int, int], FrozenSet[Vertex]]
    edge: Dict[Tuple[int, int], FrozenSet[Tuple[Vertex, Vertex]]]


@dataclass(frozen=True)
class _CachedLowLevelResult:
    """Immutable cached low-level result; timeout results are never cached."""

    path: Optional[Tuple[JointConfig, ...]]
    status: str


@dataclass(frozen=True)
class Constraint:
    kind: str          # "vertex" or "edge"
    agent: int
    time: int
    u: Vertex          # vertex for vertex constraints; source for edge constraints
    v: Optional[Vertex] = None  # target for edge constraints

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
    M: FrozenSet[MetaAgent]
    C: FrozenSet[Constraint]
    Pi: Dict[MetaAgent, JointPath]
    cost: int
    m_new: Optional[MetaAgent] = None


class CBSStar:
    LOOP_DETECTION_IMPLEMENTATION = "candidate_first_nonterminal_v4"

    """
    Complete CBS with loop-based meta-agent merging.

    The algorithm extends CBS by detecting repeated joint configurations
    involving the most recently replanned meta-agent. When such a loop is
    detected, the involved meta-agents are merged and replanned jointly.
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "SOC",
        max_runtime_sec: Optional[float] = None,
    ):
        self.graph = {v: list(nbrs) for v, nbrs in graph.items()}
        self.starts = dict(starts)
        self.goals = dict(goals)
        self.agents = tuple(sorted(starts.keys()))
        self.objective = objective
        self.max_runtime_sec = max_runtime_sec

        self.vertices = set(self.graph.keys())
        for neighbors in self.graph.values():
            self.vertices.update(neighbors)

        for v in self.vertices:
            self.graph.setdefault(v, [])

        self.reverse_graph = self._build_reverse_graph()
        self.dist_to_goal = {
            a: self._compute_distances_to_goal(self.goals[a])
            for a in self.agents
        }

        # Low-level results depend only on the replanned meta-agent and the
        # constraints that mention one of its agents. Successful paths and
        # certified failures are reusable across CT nodes; timeouts are not.
        self._low_level_cache: Dict[
            Tuple[MetaAgent, FrozenSet[Constraint]],
            _CachedLowLevelResult,
        ] = {}

        # Meta-agent membership is immutable. Cache its deterministic tuple
        # representation because singleton membership is queried throughout
        # conflict detection, low-level search, and loop detection.
        self._agents_tuple_cache: Dict[MetaAgent, Tuple[int, ...]] = {}

        self._timed_out = False

    def timed_out(self, deadline: Optional[float]) -> bool:
        return deadline is not None and time.perf_counter() >= deadline

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        reverse = {v: [] for v in self.vertices}

        for u, nbrs in self.graph.items():
            for v in nbrs:
                reverse.setdefault(v, []).append(u)

        return reverse

    def _compute_distances_to_goal(self, goal: Vertex) -> Dict[Vertex, int]:
        """
        Compute shortest-path distances from every reachable vertex to the given
        goal vertex by running BFS backward from the goal.
        """
        dist = {goal: 0}
        q = deque([goal])

        while q:
            v = q.popleft()

            for u in self.reverse_graph.get(v, []):
                if u not in dist:
                    dist[u] = dist[v] + 1
                    q.append(u)

        return dist

    def _agents_of(self, m: MetaAgent) -> Tuple[int, ...]:
        cached = self._agents_tuple_cache.get(m)
        if cached is None:
            cached = tuple(sorted(m))
            self._agents_tuple_cache[m] = cached
        return cached

    def _q_start(self, m: MetaAgent) -> JointConfig:
        return tuple(self.starts[a] for a in self._agents_of(m))

    def _q_goal(self, m: MetaAgent) -> JointConfig:
        return tuple(self.goals[a] for a in self._agents_of(m))

    def _loc_meta(self, path: JointPath, t: int) -> JointConfig:
        return path[t] if t < len(path) else path[-1]

    def _loc_agent(
        self,
        Pi: Dict[MetaAgent, JointPath],
        M: FrozenSet[MetaAgent],
        a: int,
        t: int,
    ) -> Vertex:
        for m in M:
            if a in m:
                idx = self._agents_of(m).index(a)
                return self._loc_meta(Pi[m], t)[idx]

        raise KeyError(a)

    def _max_final_time(self, Pi: Dict[MetaAgent, JointPath]) -> int:
        return max((len(p) - 1 for p in Pi.values()), default=0)

    def delta(self, m: MetaAgent, q: JointConfig, q_next: JointConfig) -> int:
        if self.objective == "makespan":
            return 1

        if self.objective != "SOC":
            raise ValueError(f"Unknown objective: {self.objective}")

        q_goal = self._q_goal(m)

        return sum(
            0 if q[i] == q_goal[i] and q_next[i] == q_goal[i] else 1
            for i in range(len(q))
        )

    def _single_agent_transition_cost(
        self,
        agent: int,
        source: Vertex,
        target: Vertex,
    ) -> int:
        """Return the direct transition cost for a singleton meta-agent.

        This is equivalent to ``delta()`` for ``frozenset({agent})`` but avoids
        constructing one-element joint configurations and goal tuples.
        """
        if self.objective == "makespan":
            return 1

        if self.objective != "SOC":
            raise ValueError(f"Unknown objective: {self.objective}")

        goal = self.goals[agent]
        return 0 if source == goal and target == goal else 1

    def path_cost(self, m: MetaAgent, path: JointPath) -> int:
        return sum(
            self.delta(m, path[i], path[i + 1])
            for i in range(len(path) - 1)
        )

    def solution_cost(self, Pi: Dict[MetaAgent, JointPath]) -> int:
        if not Pi:
            return 0
        
        if self.objective == "SOC":
            return sum(self.path_cost(m, p) for m, p in Pi.items())

        if self.objective == "makespan":
            return max(len(p) - 1 for p in Pi.values())

        raise ValueError(f"Unknown objective: {self.objective}")

    def heuristic(self, m: MetaAgent, q: JointConfig) -> int:
        agents = self._agents_of(m)

        if self.objective == "SOC":
            return sum(
                self.dist_to_goal[a].get(q[i], 10**9)
                for i, a in enumerate(agents)
            )

        if self.objective == "makespan":
            return max(
                self.dist_to_goal[a].get(q[i], 10**9)
                for i, a in enumerate(agents)
            )

        raise ValueError(f"Unknown objective: {self.objective}")

    @staticmethod
    def _relevant_constraints(
        m: MetaAgent,
        C: FrozenSet[Constraint],
    ) -> FrozenSet[Constraint]:
        """Return only constraints that can affect ``m``."""
        return frozenset(c for c in C if c.agent in m)

    def _agent_path_views(
        self,
        Pi: Dict[MetaAgent, JointPath],
    ) -> Dict[int, Tuple[JointPath, int]]:
        """Map each agent to its joint path and local component index.

        Unlike ``_agent_paths()``, this creates only O(k) lightweight views
        and does not copy every vertex of every path at each CT node.
        """
        views: Dict[int, Tuple[JointPath, int]] = {}
        for meta_agent, joint_path in Pi.items():
            for local_i, agent in enumerate(self._agents_of(meta_agent)):
                views[agent] = (joint_path, local_i)
        return views

    def _agent_paths(
        self,
        Pi: Dict[MetaAgent, JointPath],
    ) -> Dict[int, List[Vertex]]:
        """Compatibility helper that materializes individual paths."""
        paths: Dict[int, List[Vertex]] = {}
        for agent, (joint_path, local_i) in self._agent_path_views(Pi).items():
            paths[agent] = [config[local_i] for config in joint_path]
        return paths

    @staticmethod
    def _view_loc(view: Tuple[JointPath, int], t: int) -> Vertex:
        path, local_i = view
        config = path[t] if t < len(path) else path[-1]
        return config[local_i]

    @staticmethod
    def _path_loc(path: Sequence[Vertex], t: int) -> Vertex:
        return path[t] if t < len(path) else path[-1]

    def _compile_constraints(
        self,
        m: MetaAgent,
        C: FrozenSet[Constraint],
    ) -> _ConstraintIndex:
        """Compile the constraints relevant to ``m`` once per low-level call."""
        local_index = {
            agent: index
            for index, agent in enumerate(self._agents_of(m))
        }

        vertex: Dict[Tuple[int, int], Set[Vertex]] = {}
        edge: Dict[
            Tuple[int, int],
            Set[Tuple[Vertex, Vertex]],
        ] = {}
        latest_time = -1

        for constraint in C:
            index = local_index.get(constraint.agent)
            if index is None:
                continue

            latest_time = max(latest_time, constraint.time)

            if constraint.kind == "vertex":
                vertex.setdefault(
                    (index, constraint.time),
                    set(),
                ).add(constraint.u)
            elif constraint.kind == "edge":
                if constraint.v is None:
                    raise ValueError("Edge constraint is missing its target.")
                edge.setdefault(
                    (index, constraint.time),
                    set(),
                ).add((constraint.u, constraint.v))
            else:
                raise ValueError(f"Unknown constraint kind: {constraint.kind}")

        return _ConstraintIndex(
            latest_time=latest_time,
            vertex={key: frozenset(values) for key, values in vertex.items()},
            edge={key: frozenset(values) for key, values in edge.items()},
        )

    def _check_deadline(self, deadline: Optional[float]) -> None:
        if self.timed_out(deadline):
            raise _SearchTimeout

    def _joint_successors(
        self,
        q: JointConfig,
        constraint_index: Optional[_ConstraintIndex] = None,
        time_step: Optional[int] = None,
        deadline: Optional[float] = None,
    ) -> Iterator[JointConfig]:
        """Generate valid joint moves while pruning invalid partial moves.

        Agents are assigned one at a time. Vertex collisions, edge swaps, and
        indexed CBS constraints are checked as soon as they become decidable,
        avoiding construction of the complete Cartesian product.
        """
        number_agents = len(q)
        assigned: List[Optional[Vertex]] = [None] * number_agents
        occupied: Set[Vertex] = set()

        # A constraint on the current state invalidates every outgoing move.
        if constraint_index is not None and time_step is not None:
            for local_i, source in enumerate(q):
                if source in constraint_index.vertex.get(
                    (local_i, time_step),
                    frozenset(),
                ):
                    return

        operations = 0

        def checkpoint() -> None:
            nonlocal operations
            operations += 1
            # Checking periodically avoids a costly clock call for every tiny
            # operation while still interrupting a large Cartesian expansion.
            if operations % 128 == 0:
                self._check_deadline(deadline)

        def backtrack(local_i: int) -> Iterator[JointConfig]:
            checkpoint()

            if local_i == number_agents:
                yield tuple(assigned)  # type: ignore[arg-type]
                return

            source = q[local_i]
            choices = tuple(
                dict.fromkeys((source, *self.graph.get(source, ())))
            )

            for target in choices:
                checkpoint()

                # Vertex conflict with an already assigned agent.
                if target in occupied:
                    continue

                # Edge-swap conflict with an already assigned agent.
                has_swap = False
                for previous in range(local_i):
                    previous_target = assigned[previous]
                    if (
                        previous_target == source
                        and target == q[previous]
                        and (
                            target != source
                            or previous_target != q[previous]
                        )
                    ):
                        has_swap = True
                        break

                if has_swap:
                    continue

                if constraint_index is not None and time_step is not None:
                    if target in constraint_index.vertex.get(
                        (local_i, time_step + 1),
                        frozenset(),
                    ):
                        continue

                    if (source, target) in constraint_index.edge.get(
                        (local_i, time_step),
                        frozenset(),
                    ):
                        continue

                assigned[local_i] = target
                occupied.add(target)

                yield from backtrack(local_i + 1)

                occupied.remove(target)
                assigned[local_i] = None

        self._check_deadline(deadline)
        yield from backtrack(0)

    # Retain the original raw Cartesian-product helper for compatibility.
    # The low-level searches use _joint_successors() instead.
    def successors(self, q: JointConfig) -> Iterator[JointConfig]:
        choices = [
            tuple(dict.fromkeys((vertex, *self.graph.get(vertex, ()))))
            for vertex in q
        ]
        for q_next in itertools.product(*choices):
            yield tuple(q_next)

    def has_internal_conflict(
        self,
        q: JointConfig,
        q_next: JointConfig,
    ) -> bool:
        # Kept as a public validation helper. The optimized generator performs
        # these checks incrementally and therefore does not call this method.
        if len(set(q_next)) < len(q_next):
            return True

        for i in range(len(q)):
            for j in range(i + 1, len(q)):
                if q[i] == q_next[j] and q[j] == q_next[i]:
                    if q[i] != q_next[i] or q[j] != q_next[j]:
                        return True

        return False

    def violates_constraints(
        self,
        m: MetaAgent,
        q: JointConfig,
        q_next: JointConfig,
        t: int,
        C: FrozenSet[Constraint],
    ) -> bool:
        """Compatibility wrapper using the same compiled constraint format."""
        index = self._compile_constraints(m, C)

        for local_i, source in enumerate(q):
            if source in index.vertex.get((local_i, t), frozenset()):
                return True
            if q_next[local_i] in index.vertex.get(
                (local_i, t + 1),
                frozenset(),
            ):
                return True
            if (source, q_next[local_i]) in index.edge.get(
                (local_i, t),
                frozenset(),
            ):
                return True

        return False

    @staticmethod
    def _safe_terminal_indexed(
        q: JointConfig,
        t: int,
        index: _ConstraintIndex,
    ) -> bool:
        # CBS edge constraints represent non-wait traversals, so only future
        # vertex constraints can invalidate waiting forever at q.
        for (local_i, constrained_time), vertices in index.vertex.items():
            if constrained_time >= t and q[local_i] in vertices:
                return False
        return True

    def safe_terminal(
        self,
        m: MetaAgent,
        q: JointConfig,
        t: int,
        C: FrozenSet[Constraint],
    ) -> bool:
        """Return whether ``m`` can wait at ``q`` forever from time ``t``."""
        return self._safe_terminal_indexed(
            q,
            t,
            self._compile_constraints(m, C),
        )

    def has_future_constraint(
        self,
        m: MetaAgent,
        t: int,
        C: FrozenSet[Constraint],
    ) -> bool:
        return self._compile_constraints(m, C).latest_time >= t

    @staticmethod
    def _pack_singleton_vertex_path(path: Sequence[Vertex]) -> JointPath:
        """Convert a single-agent vertex path to CBS*'s joint-path format."""
        return [(vertex,) for vertex in path]

    def _single_agent_shortest_path_no_time(
        self,
        agent: int,
        start: Vertex,
        goal: Vertex,
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, str]:
        """Direct single-agent A* after all temporal constraints expire.

        This mirrors optimized CBS's finite suffix search and avoids invoking
        the general recursive joint-successor generator for singleton
        meta-agents.
        """
        h_start = self.dist_to_goal[agent].get(start, 10**9)
        if h_start >= 10**9:
            return None, 0, "fail"

        counter = itertools.count()
        open_list = [(h_start, h_start, 0, next(counter), start)]
        best_g: Dict[Vertex, int] = {start: 0}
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
                vertex_path: List[Vertex] = []
                current: Optional[Vertex] = vertex
                while current is not None:
                    vertex_path.append(current)
                    current = parent[current]
                vertex_path.reverse()
                return (
                    self._pack_singleton_vertex_path(vertex_path),
                    expansions,
                    "success",
                )

            # Waiting is unnecessary once all temporal constraints have
            # expired: a simple shortest path to the goal is sufficient.
            for target in self.graph.get(vertex, ()):
                new_g = g + self._single_agent_transition_cost(
                    agent,
                    vertex,
                    target,
                )

                if new_g >= best_g.get(target, 10**18):
                    continue

                h = self.dist_to_goal[agent].get(target, 10**9)
                if h >= 10**9:
                    continue

                best_g[target] = new_g
                parent[target] = vertex
                heapq.heappush(
                    open_list,
                    (new_g + h, h, new_g, next(counter), target),
                )

        return None, expansions, "fail"

    def _single_agent_low_level_search_uncached(
        self,
        m: MetaAgent,
        C: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, str]:
        """Direct constrained A* for a singleton meta-agent.

        The search is algorithmically identical to the optimized CBS
        single-agent low-level search, but its returned path is wrapped in
        one-element joint configurations to preserve the CBS* interface.
        """
        if len(m) != 1:
            raise ValueError("Singleton low-level search requires one agent")

        agent = next(iter(m))
        start = self.starts[agent]
        goal = self.goals[agent]
        h_start = self.dist_to_goal[agent].get(start, 10**9)

        if h_start >= 10**9:
            return None, 0, "fail"

        index = self._compile_constraints(m, C)

        if start in index.vertex.get((0, 0), frozenset()):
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

        best_path: Optional[JointPath] = None
        best_cost = 10**18
        expansions = 0

        def reconstruct(state: Tuple[Vertex, int]) -> JointPath:
            vertex_path: List[Vertex] = []
            current: Optional[Tuple[Vertex, int]] = state
            while current is not None:
                vertex_path.append(current[0])
                current = parent[current]
            vertex_path.reverse()
            return self._pack_singleton_vertex_path(vertex_path)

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
                and self._safe_terminal_indexed((vertex,), t, index)
            ):
                return reconstruct(state), expansions, "success"

            if index.latest_time < t:
                suffix, suffix_expansions, suffix_status = (
                    self._single_agent_shortest_path_no_time(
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
                    prefix = reconstruct(state)
                    candidate = prefix + suffix[1:]
                    candidate_cost = g + sum(
                        self._single_agent_transition_cost(
                            agent,
                            suffix[i][0],
                            suffix[i + 1][0],
                        )
                        for i in range(len(suffix) - 1)
                    )

                    if candidate_cost < best_cost:
                        best_path = candidate
                        best_cost = candidate_cost

                # Avoid unbounded time-expanded states after the last relevant
                # temporal constraint.
                continue

            choices = tuple(
                dict.fromkeys((vertex, *self.graph.get(vertex, ())))
            )

            for target in choices:
                if self.timed_out(deadline):
                    return None, expansions, "timeout"

                if target in index.vertex.get((0, t + 1), frozenset()):
                    continue

                if (vertex, target) in index.edge.get(
                    (0, t),
                    frozenset(),
                ):
                    continue

                next_state = (target, t + 1)
                new_g = g + self._single_agent_transition_cost(
                    agent,
                    vertex,
                    target,
                )

                if new_g >= best_g.get(next_state, 10**18):
                    continue

                h = self.dist_to_goal[agent].get(target, 10**9)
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

    def shortest_path_no_time(
        self,
        m: MetaAgent,
        q_start: JointConfig,
        q_goal: JointConfig,
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, str]:
        """A* in the finite timeless joint-configuration graph."""
        h_start = self.heuristic(m, q_start)
        if h_start >= 10**9:
            return None, 0, "fail"

        counter = itertools.count()
        # f, h, g, tie, configuration
        OPEN = [(h_start, h_start, 0, next(counter), q_start)]
        best = {q_start: 0}
        parent: Dict[JointConfig, Optional[JointConfig]] = {q_start: None}
        expansions = 0

        try:
            while OPEN:
                self._check_deadline(deadline)
                _f, _h, g, _idx, q = heapq.heappop(OPEN)

                if g != best.get(q):
                    continue

                expansions += 1

                if q == q_goal:
                    path: JointPath = []
                    cur: Optional[JointConfig] = q
                    while cur is not None:
                        path.append(cur)
                        cur = parent[cur]
                    path.reverse()
                    return path, expansions, "success"

                for q_next in self._joint_successors(
                    q,
                    deadline=deadline,
                ):
                    ng = g + self.delta(m, q, q_next)
                    if ng >= best.get(q_next, 10**18):
                        continue

                    best[q_next] = ng
                    parent[q_next] = q
                    h = self.heuristic(m, q_next)
                    heapq.heappush(
                        OPEN,
                        (ng + h, h, ng, next(counter), q_next),
                    )

        except _SearchTimeout:
            return None, expansions, "timeout"

        return None, expansions, "fail"

    def _low_level_search_uncached(
        self,
        m: MetaAgent,
        C: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, str]:
        """Run the direct singleton search or the generic joint search.

        Singleton meta-agents use the same direct low-level A* structure as
        optimized CBS. Joint configurations and recursive successor generation
        are used only after agents have actually been merged.
        """
        if len(m) == 1:
            return self._single_agent_low_level_search_uncached(
                m,
                C,
                deadline,
            )

        q_start = self._q_start(m)
        q_goal = self._q_goal(m)
        h_start = self.heuristic(m, q_start)

        if h_start >= 10**9:
            return None, 0, "fail"

        index = self._compile_constraints(m, C)

        # Reject a vertex constraint on the initial configuration immediately.
        for local_i, source in enumerate(q_start):
            if source in index.vertex.get((local_i, 0), frozenset()):
                return None, 0, "fail"

        counter = itertools.count()
        start_state = (q_start, 0)

        # f, h, g, tie, configuration, time
        OPEN = [
            (h_start, h_start, 0, next(counter), q_start, 0)
        ]

        # Best-g suppression happens before insertion into OPEN.
        best_g: Dict[Tuple[JointConfig, int], int] = {start_state: 0}
        parent: Dict[
            Tuple[JointConfig, int],
            Optional[Tuple[JointConfig, int]],
        ] = {start_state: None}

        pi_best: Optional[JointPath] = None
        c_best = 10**18
        expansions = 0

        def reconstruct(state: Tuple[JointConfig, int]) -> JointPath:
            path: JointPath = []
            current: Optional[Tuple[JointConfig, int]] = state
            while current is not None:
                path.append(current[0])
                current = parent[current]
            path.reverse()
            return path

        try:
            while OPEN:
                self._check_deadline(deadline)
                f, _h, g, _tie, q, t = heapq.heappop(OPEN)
                current_state = (q, t)

                if g != best_g.get(current_state):
                    continue

                if pi_best is not None and c_best <= f:
                    return pi_best, expansions, "success"

                expansions += 1

                if q == q_goal and self._safe_terminal_indexed(q, t, index):
                    return reconstruct(current_state), expansions, "success"

                if index.latest_time < t:
                    rho, suffix_expansions, suffix_status = (
                        self.shortest_path_no_time(
                            m,
                            q,
                            q_goal,
                            deadline,
                        )
                    )
                    expansions += suffix_expansions

                    if suffix_status == "timeout":
                        return None, expansions, "timeout"

                    if rho is not None:
                        prefix = reconstruct(current_state)
                        pi = prefix + rho[1:]
                        c = g + self.path_cost(m, rho)

                        if c < c_best:
                            pi_best = pi
                            c_best = c

                    # Do not create unbounded time states after all relevant
                    # temporal constraints have expired.
                    continue

                for q_next in self._joint_successors(
                    q,
                    constraint_index=index,
                    time_step=t,
                    deadline=deadline,
                ):
                    next_state = (q_next, t + 1)
                    ng = g + self.delta(m, q, q_next)

                    if ng >= best_g.get(next_state, 10**18):
                        continue

                    best_g[next_state] = ng
                    parent[next_state] = current_state
                    h = self.heuristic(m, q_next)
                    heapq.heappush(
                        OPEN,
                        (ng + h, h, ng, next(counter), q_next, t + 1),
                    )

        except _SearchTimeout:
            return None, expansions, "timeout"

        if pi_best is not None:
            return pi_best, expansions, "success"

        return None, expansions, "fail"

    def _low_level_with_cache(
        self,
        m: MetaAgent,
        C: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, str, bool]:
        """Run or reuse a low-level search.

        The Boolean return value indicates a cache hit. Cached paths are copied
        before returning so callers cannot mutate the stored result.
        """
        relevant = self._relevant_constraints(m, C)
        key = (m, relevant)
        cached = self._low_level_cache.get(key)

        if cached is not None:
            path = list(cached.path) if cached.path is not None else None
            return path, 0, cached.status, True

        path, expansions, status = self._low_level_search_uncached(
            m,
            relevant,
            deadline,
        )

        if status != "timeout":
            self._low_level_cache[key] = _CachedLowLevelResult(
                path=tuple(path) if path is not None else None,
                status=status,
            )

        return path, expansions, status, False

    def low_level_search(
        self,
        m: MetaAgent,
        C: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, str]:
        """Cached public low-level-search interface."""
        path, expansions, status, _cache_hit = self._low_level_with_cache(
            m,
            C,
            deadline,
        )
        return path, expansions, status

    def find_first_conflict(
        self,
        Pi: Dict[MetaAgent, JointPath],
        M: FrozenSet[MetaAgent],
    ) -> Optional[Conflict]:
        """Return the first conflict without materializing individual paths.

        Each agent is represented by a lightweight ``(joint_path, index)``
        view, avoiding the O(kT) path-copy allocation previously performed at
        every expanded CT node. Conflict order is unchanged.
        """
        del M  # Pi already identifies the current partition.
        views = self._agent_path_views(Pi)
        final_time = max(
            (len(path) - 1 for path, _local_i in views.values()),
            default=0,
        )

        for t in range(final_time + 1):
            first_at_vertex: Dict[Vertex, int] = {}
            best_vertex_pair: Optional[Tuple[int, int, Vertex]] = None

            for agent in self.agents:
                vertex = self._view_loc(views[agent], t)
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
                view = views[agent]
                source = self._view_loc(view, t)
                target = self._view_loc(view, t + 1)
                if source == target:
                    continue

                other = traversed.get((target, source))
                if other is not None:
                    if other < agent:
                        candidate = (
                            other, agent, target, source, source, target
                        )
                    else:
                        candidate = (
                            agent, other, source, target, target, source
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

    def constraint_from_conflict(
        self,
        chi: Conflict,
        a: int,
    ) -> Constraint:
        if chi.kind == "vertex":
            return Constraint.vertex(a, chi.vertex, chi.time)

        if chi.kind == "edge":
            if a == chi.a1:
                return Constraint.edge(a, chi.u1, chi.v1, chi.time)

            if a == chi.a2:
                return Constraint.edge(a, chi.u2, chi.v2, chi.time)

        raise ValueError("Agent is not involved in the conflict.")

    def _terminal_waiting_prefix(
        self,
        Pi: Dict[MetaAgent, JointPath],
        M: FrozenSet[MetaAgent],
        T: int,
    ) -> Dict[MetaAgent, List[int]]:
        """Build inclusive non-goal prefix counts for compatibility/tests."""
        prefix: Dict[MetaAgent, List[int]] = {}
        for meta_agent in M:
            q_goal = self._q_goal(meta_agent)
            pref = [0]
            path = Pi[meta_agent]
            for t in range(T + 1):
                pref.append(
                    pref[-1] + int(self._loc_meta(path, t) != q_goal)
                )
            prefix[meta_agent] = pref
        return prefix

    def _is_terminal_waiting(
        self,
        terminal_prefix: Dict[MetaAgent, List[int]],
        m: MetaAgent,
        t1: int,
        t2: int,
    ) -> bool:
        """Return True iff ``m`` is at its joint goal throughout [t1, t2]."""
        return terminal_prefix[m][t2 + 1] - terminal_prefix[m][t1] == 0

    def detect_joint_loop(
        self,
        Pi: Dict[MetaAgent, JointPath],
        M: FrozenSet[MetaAgent],
        m_new: MetaAgent,
    ) -> FrozenSet[MetaAgent]:
        """Return the first repeated set of nonterminal meta-agents.

        This candidate-first implementation optimizes the overwhelmingly
        common no-merge case. It first inspects only the explicit path of
        ``m_new``. If that path has no nonterminal repeated configuration, the
        function returns after O(T) work without touching any other path.

        Candidate pairs are then examined in the original deterministic order
        (``t1`` first, then ``t2``). Other meta-agents are inspected only for
        actual candidates. A meta-agent is included exactly when it repeats at
        the selected endpoints and is not continuously waiting at its joint
        goal over the interval.
        """
        path_new = Pi[m_new]
        last_new = len(path_new) - 1
        final_time = self._max_final_time(Pi)
        if last_new <= 0 or final_time <= 0:
            return frozenset()

        goal_new = self._q_goal(m_new)

        # Prefix count of non-goal configurations on m_new's explicit path.
        # Terminal padding need not be scanned: if a padded endpoint could
        # witness a nonterminal goal-return loop, the explicit final goal
        # occurrence is an earlier endpoint for the same loop.
        non_goal_prefix_new = [0]
        occurrences: Dict[JointConfig, List[int]] = {}
        for t, config in enumerate(path_new):
            non_goal_prefix_new.append(
                non_goal_prefix_new[-1] + int(config != goal_new)
            )
            occurrences.setdefault(config, []).append(t)

        # Preserve the original implicit terminal padding semantics without
        # materializing a padded timeline. Only the goal configuration can be
        # repeated after the explicit path ends.
        if final_time > last_new:
            occurrences.setdefault(goal_new, []).extend(
                range(last_new + 1, final_time + 1)
            )

        # Partner summaries are constructed lazily and only if m_new itself
        # has a meaningful repetition.
        partner_summaries: Dict[
            MetaAgent,
            Tuple[JointPath, JointConfig, List[int]],
        ] = {}

        def partner_summary(
            meta_agent: MetaAgent,
        ) -> Tuple[JointPath, JointConfig, List[int]]:
            summary = partner_summaries.get(meta_agent)
            if summary is not None:
                return summary

            path = Pi[meta_agent]
            goal = self._q_goal(meta_agent)
            prefix = [0]
            for config in path:
                prefix.append(prefix[-1] + int(config != goal))
            summary = (path, goal, prefix)
            partner_summaries[meta_agent] = summary
            return summary

        def eligible_at_pair(meta_agent: MetaAgent, t1: int, t2: int) -> bool:
            path, goal, prefix = partner_summary(meta_agent)
            last = len(path) - 1
            config1 = path[t1] if t1 <= last else path[last]
            config2 = path[t2] if t2 <= last else path[last]

            if config1 != config2:
                return False

            # A repeated non-goal endpoint is immediately nonterminal.
            if config1 != goal:
                return True

            # After a valid path ends, it remains at its joint goal. Clamp the
            # interval to the explicit path when counting non-goal states.
            start = min(t1, last)
            end = min(t2, last)
            return prefix[end + 1] - prefix[start] > 0

        # Preserve the original t1-major, then t2-major witness order.
        for t1 in range(last_new + 1):
            config_new = path_new[t1]
            repeated_times = occurrences[config_new]
            first_later = bisect_right(repeated_times, t1)

            for t2 in repeated_times[first_later:]:
                # m_new must itself be a nonterminal member of the merge.
                if config_new == goal_new:
                    end_new = min(t2, last_new)
                    if (
                        non_goal_prefix_new[end_new + 1]
                        - non_goal_prefix_new[t1]
                        == 0
                    ):
                        continue

                looping: Set[MetaAgent] = {m_new}
                for meta_agent in M:
                    if meta_agent == m_new:
                        continue
                    if eligible_at_pair(meta_agent, t1, t2):
                        looping.add(meta_agent)

                if len(looping) >= 2:
                    return frozenset(looping)

        return frozenset()

    def solve(self, verbose: bool = False):
        """Run CBS-Star and return ``(solution, statistics)``.

        Expansion counters are reported at two distinct search levels:

        ``ct_expansions``
            Number of high-level constraint-tree nodes popped from OPEN.

        ``low_level_expansions``
            Number of states expanded by all low-level searches, including
            root planning, conflict-driven replanning, and merged-agent
            replanning.

        ``total_expansions``
            The sum of the two counters above.  This is useful as a rough count
            of all search nodes expanded by CBS-Star, but the separate
            counters should still be reported because a CT-node expansion and
            a low-level state expansion have different costs.
        """
        deadline = (
            time.perf_counter() + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )

        # Do not retain benchmark work from a prior solve() invocation.
        self._low_level_cache.clear()

        root_M = frozenset(frozenset([a]) for a in self.agents)
        root_C = frozenset()
        root_Pi = {}

        # High-level statistics.
        ct_expansions = 0
        generated = 0
        merges = 0
        merge_replan_successes = 0
        merge_replan_failures = 0
        merge_sizes: List[int] = []
        max_meta_agent_size = max((len(m) for m in root_M), default=0)

        # Low-level statistics.  Keep both totals and a phase breakdown so that
        # expensive merged-agent searches are not hidden behind a small CT
        # expansion count.
        low_level_calls = 0
        low_level_expansions = 0
        low_level_time_sec = 0.0
        low_level_cache_hits = 0
        low_level_cache_misses = 0
        singleton_low_level_calls = 0
        singleton_low_level_expansions = 0
        joint_low_level_calls = 0
        joint_low_level_expansions = 0

        conflict_detection_calls = 0
        conflict_detection_time_sec = 0.0
        loop_detection_calls = 0
        loop_detection_time_sec = 0.0

        root_low_level_calls = 0
        root_low_level_expansions = 0
        root_low_level_time_sec = 0.0

        conflict_low_level_calls = 0
        conflict_low_level_expansions = 0
        conflict_low_level_time_sec = 0.0

        merge_low_level_calls = 0
        merge_low_level_expansions = 0
        merge_low_level_time_sec = 0.0

        log = []

        def run_low_level(
            m: MetaAgent,
            C: FrozenSet[Constraint],
            phase: str,
        ) -> Tuple[Optional[JointPath], int, str]:
            """Run and instrument one low-level search."""
            nonlocal low_level_calls
            nonlocal low_level_expansions
            nonlocal low_level_time_sec
            nonlocal low_level_cache_hits
            nonlocal low_level_cache_misses
            nonlocal singleton_low_level_calls
            nonlocal singleton_low_level_expansions
            nonlocal joint_low_level_calls
            nonlocal joint_low_level_expansions
            nonlocal root_low_level_calls
            nonlocal root_low_level_expansions
            nonlocal root_low_level_time_sec
            nonlocal conflict_low_level_calls
            nonlocal conflict_low_level_expansions
            nonlocal conflict_low_level_time_sec
            nonlocal merge_low_level_calls
            nonlocal merge_low_level_expansions
            nonlocal merge_low_level_time_sec

            t0 = time.perf_counter()
            path, expansions, status, cache_hit = self._low_level_with_cache(
                m, C, deadline
            )
            elapsed = time.perf_counter() - t0

            low_level_calls += 1
            if cache_hit:
                low_level_cache_hits += 1
            else:
                low_level_cache_misses += 1
            low_level_expansions += expansions
            low_level_time_sec += elapsed

            if len(m) == 1:
                singleton_low_level_calls += 1
                singleton_low_level_expansions += expansions
            else:
                joint_low_level_calls += 1
                joint_low_level_expansions += expansions

            if phase == "root":
                root_low_level_calls += 1
                root_low_level_expansions += expansions
                root_low_level_time_sec += elapsed
            elif phase == "conflict":
                conflict_low_level_calls += 1
                conflict_low_level_expansions += expansions
                conflict_low_level_time_sec += elapsed
            elif phase == "merge":
                merge_low_level_calls += 1
                merge_low_level_expansions += expansions
                merge_low_level_time_sec += elapsed
            else:
                raise ValueError(f"Unknown low-level phase: {phase}")

            return path, expansions, status

        def make_info(status: str) -> Dict[str, object]:
            """Build one consistent statistics dictionary for every exit."""
            return {
                "status": status,
                # High-level work.
                "ct_expansions": ct_expansions,
                "high_level_expansions": ct_expansions,
                "generated": generated,
                "merges": merges,
                "merge_replan_successes": merge_replan_successes,
                "merge_replan_failures": merge_replan_failures,
                "merge_sizes": list(merge_sizes),
                "max_meta_agent_size": max_meta_agent_size,
                # Low-level work.
                "low_level_calls": low_level_calls,
                "low_level_expansions": low_level_expansions,
                "low_level_time_sec": low_level_time_sec,
                "low_level_cache_hits": low_level_cache_hits,
                "low_level_cache_misses": low_level_cache_misses,
                "low_level_cache_entries": len(self._low_level_cache),
                "singleton_low_level_calls": singleton_low_level_calls,
                "singleton_low_level_expansions": (
                    singleton_low_level_expansions
                ),
                "joint_low_level_calls": joint_low_level_calls,
                "joint_low_level_expansions": joint_low_level_expansions,
                "conflict_detection_calls": conflict_detection_calls,
                "conflict_detection_time_sec": conflict_detection_time_sec,
                "loop_detection_calls": loop_detection_calls,
                "loop_detection_time_sec": loop_detection_time_sec,
                "loop_detection_implementation": (
                    self.LOOP_DETECTION_IMPLEMENTATION
                ),
                "root_low_level_calls": root_low_level_calls,
                "root_low_level_expansions": root_low_level_expansions,
                "root_low_level_time_sec": root_low_level_time_sec,
                "conflict_low_level_calls": conflict_low_level_calls,
                "conflict_low_level_expansions": conflict_low_level_expansions,
                "conflict_low_level_time_sec": conflict_low_level_time_sec,
                "merge_low_level_calls": merge_low_level_calls,
                "merge_low_level_expansions": merge_low_level_expansions,
                "merge_low_level_time_sec": merge_low_level_time_sec,
                # A convenient aggregate.  Keep the components as the primary
                # values because the two expansion types are not equally costly.
                "total_expansions": ct_expansions + low_level_expansions,
                "log": log,
            }

        # Root node: plan each singleton meta-agent independently.
        for m in root_M:
            if self.timed_out(deadline):
                return None, make_info("timeout")

            path, _expansions, status = run_low_level(m, root_C, "root")

            if status == "timeout":
                return None, make_info("timeout")

            if path is None:
                return None, make_info("no_solution_at_root")

            root_Pi[m] = path

        root = CTNode(
            M=root_M,
            C=root_C,
            Pi=root_Pi,
            cost=self.solution_cost(root_Pi),
            m_new=None,
        )

        OPEN = []
        counter = itertools.count()
        heapq.heappush(OPEN, (root.cost, next(counter), root))
        generated = 1

        while OPEN:
            if self.timed_out(deadline):
                return None, make_info("timeout")

            _cost, _idx, N = heapq.heappop(OPEN)
            ct_expansions += 1

            if verbose:
                log.append(
                    f"Pop CT node {ct_expansions}: "
                    f"cost={N.cost}, M={[sorted(m) for m in N.M]}, |C|={len(N.C)}"
                )

            # Loop detection and merging.
            if N.m_new is not None:
                loop_detection_calls += 1
                detection_started = time.perf_counter()
                S = self.detect_joint_loop(N.Pi, N.M, N.m_new)
                loop_detection_time_sec += (
                    time.perf_counter() - detection_started
                )
            else:
                S = frozenset()

            if S:
                merges += 1
                merged = frozenset().union(*S)
                merge_sizes.append(len(merged))
                max_meta_agent_size = max(max_meta_agent_size, len(merged))

                new_M = frozenset((N.M - S) | {merged})
                new_Pi = dict(N.Pi)
                removed_cost = 0

                for m in S:
                    if self.objective == "SOC":
                        removed_cost += self.path_cost(m, N.Pi[m])
                    new_Pi.pop(m, None)

                new_path, _expansions, status = run_low_level(
                    merged,
                    N.C,
                    "merge",
                )

                if status == "timeout":
                    return None, make_info("timeout")

                if verbose:
                    log.append(
                        f"  loop detected among {[sorted(m) for m in S]}; "
                        f"merge -> {sorted(merged)}; "
                        f"replan={'ok' if new_path is not None else 'fail'}"
                    )

                if new_path is not None:
                    merge_replan_successes += 1
                    new_Pi[merged] = new_path

                    child_cost = (
                        N.cost
                        - removed_cost
                        + self.path_cost(merged, new_path)
                        if self.objective == "SOC"
                        else self.solution_cost(new_Pi)
                    )
                    child = CTNode(
                        M=new_M,
                        C=N.C,
                        Pi=new_Pi,
                        cost=child_cost,
                        m_new=merged,
                    )

                    heapq.heappush(OPEN, (child.cost, next(counter), child))
                    generated += 1
                else:
                    merge_replan_failures += 1

                    # A constrained merge failure prunes only this CT branch.
                    # If the same merged meta-agent is infeasible without any
                    # CBS constraints, however, the complete instance is unsolvable.
                    relevant_constraints = frozenset(
                        c for c in N.C if c.agent in merged
                    )

                    if not relevant_constraints:
                        if verbose:
                            log.append(
                                f"  merged meta-agent {sorted(merged)} is "
                                "infeasible without relevant CBS constraints"
                            )

                        info = make_info("no_solution")
                        info["optimal"] = True
                        return None, info

                    unconstrained_path, _expansions, certificate_status = (
                        run_low_level(merged, frozenset(),  "merge")
                    )

                    if certificate_status == "timeout":
                        return None, make_info("timeout")

                    if unconstrained_path is None:
                        if verbose:
                            log.append(
                                f"  merged meta-agent {sorted(merged)} is "
                                "infeasible without CBS constraints"
                            )

                        info = make_info("no_solution")
                        info["optimal"] = True
                        return None, info

                # Whether replanning succeeds or the current branch is pruned,
                # this CT node is done.
                continue

            # Ordinary CBS conflict resolution.
            conflict_detection_calls += 1
            detection_started = time.perf_counter()
            chi = self.find_first_conflict(N.Pi, N.M)
            conflict_detection_time_sec += (
                time.perf_counter() - detection_started
            )

            if chi is None:
                info = make_info("solution")
                info["final_cost"] = N.cost
                info["optimal"] = True
                return N.Pi, info

            if verbose:
                log.append(f"  conflict: {chi}")

            for a in (chi.a1, chi.a2):
                if self.timed_out(deadline):
                    return None, make_info("timeout")

                c = self.constraint_from_conflict(chi, a)

                if c in N.C:
                    continue

                child_C = frozenset(set(N.C) | {c})
                child_M = N.M
                child_Pi = dict(N.Pi)

                m_a = next(m for m in child_M if a in m)
                old_path = N.Pi[m_a]
                child_Pi.pop(m_a, None)

                new_path, _expansions, status = run_low_level(
                    m_a,
                    child_C,
                    "conflict",
                )

                if status == "timeout":
                    return None, make_info("timeout")

                if verbose:
                    log.append(
                        f"    add {c}; replan m={sorted(m_a)} -> "
                        f"{'ok' if new_path is not None else 'fail'}"
                    )

                if new_path is None:
                    continue

                child_Pi[m_a] = new_path

                child_cost = (
                    N.cost
                    - self.path_cost(m_a, old_path)
                    + self.path_cost(m_a, new_path)
                    if self.objective == "SOC"
                    else self.solution_cost(child_Pi)
                )
                child = CTNode(
                    M=child_M,
                    C=child_C,
                    Pi=child_Pi,
                    cost=child_cost,
                    m_new=m_a,
                )

                heapq.heappush(OPEN, (child.cost, next(counter), child))
                generated += 1

        info = make_info("no_solution")
        info["optimal"] = True
        return None, info