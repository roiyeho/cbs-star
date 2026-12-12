"""CBS* with anchored merge evidence, helpful bypasses, and suffix reuse.

The recommended configuration uses merge-and-restart (the default). Local
merging remains available through merge_and_restart=False.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Hashable, Iterator, List, Optional, Set, Tuple, Union

import heapq
import itertools
import time

Vertex = Hashable

# Meta-agents, partitions, and constraint sets use frozenset because they are
# immutable search-node state and must be hashable (e.g., meta-agents are
# themselves stored inside the partition set and used in cache keys).
MetaAgent = FrozenSet[int]
ConflictSignature = Tuple[Hashable, ...]

JointConfig = Tuple[Vertex, ...]
SinglePath = List[Vertex]
JointPath = List[JointConfig]
InternalPath = Union[SinglePath, JointPath]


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

    path: Optional[Tuple[object, ...]]
    status: str


@dataclass(frozen=True)
class _CachedTimelessResult:
    """Completed unconstrained suffix; SOC cost includes settlement state."""

    path: Optional[Tuple[JointConfig, ...]]
    status: str
    cost: int
    expansions: int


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
    """Constraint-tree node containing a partition, constraints, and paths."""
    M: FrozenSet[MetaAgent]
    C: FrozenSet[Constraint]
    Pi: Dict[MetaAgent, InternalPath]
    cost: int
    m_new: Optional[MetaAgent] = None
    # Earliest conflict time at an ordinary CBS split for each spatial
    # signature on this branch since its last merge. Never mutated in place.
    conflict_history: Dict[ConflictSignature, int] = field(default_factory=dict)


class CBSStar:
    """Complete CBS with early helpful bypasses and configurable merging.

    At a conflicting CT node, inspect only the two meta-agents involved
    in the earliest conflict. Merge them only if the same spatial conflict
    caused an ordinary CBS split at an earlier time on this branch,
    AND their joint configuration repeats in the conflict-free prefix
    at or after the earliest recorded split time for that same signature.
    Otherwise use ordinary CBS splitting. Any repeated configuration
    qualifies, including goal waiting. No m_new restriction is applied.

    Before splitting OR merging, try the two ordinary CBS child replans. If an
    existing group's alternative path has the same objective cost and reduces
    the total number of conflicts, adopt only that path at the parent and
    reconsider its earliest conflict. Keep the parent's constraints and history
    of earlier splits. If neither alternative helps, apply the recurring-loop
    merge rule or the ordinary CBS split. Two certified infeasible children
    instead prove this CT branch infeasible. There is no threshold B.

    With merge_and_restart=True (default), a triggered merge permanently
    coarsens the global partition and restarts from the original starts with
    no CBS constraints. There are at most len(agents) - 1 global merges.
    With merge_and_restart=False, a merge instead coarsens only the current
    branch, retaining its constraints and the rest of OPEN. The merged group
    is replanned optimally and a single successor is inserted. On constrained
    failure, an unconstrained recheck can certify global infeasibility;
    otherwise only that branch is pruned. There are at most len(agents) - 1
    merges per branch.
    In either mode, split history is reset after a merge. The low-level
    solvers, cost ordering, cache, bypass rule, and time budget are shared.
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "sum_of_loss",
        max_runtime_sec: Optional[float] = None,
        merge_and_restart: bool = True,
    ):
        """Initialize the MAPF instance and precompute goal-distance tables."""
        self.graph = {v: list(nbrs) for v, nbrs in graph.items()}
        self.starts = dict(starts)
        self.goals = dict(goals)
        self.agents = tuple(sorted(starts.keys()))
        # Normalize harmless spelling variants at the API boundary while
        # preserving the distinction between standard SOC and sum of loss.
        objective_key = (
            objective.strip().lower().replace("-", "_").replace(" ", "_")
        )
        aliases = {
            "soc": "SOC",
            "sum_of_costs": "SOC",
            "sum_of_loss": "sum_of_loss",
            "sol": "sum_of_loss",
            "makespan": "makespan",
        }
        if objective_key not in aliases:
            valid = "SOC, sum_of_loss, or makespan"
            raise ValueError(f"Unknown objective {objective!r}; expected {valid}.")
        self.objective = aliases[objective_key]
        self.max_runtime_sec = max_runtime_sec
        self.merge_and_restart = merge_and_restart

        # Include vertices that appear only as neighbors so every vertex has
        # an explicit adjacency-list entry.
        self.vertices = set(self.graph.keys())
        for neighbors in self.graph.values():
            self.vertices.update(neighbors)

        for v in self.vertices:
            self.graph.setdefault(v, [])

        # Reverse-graph BFS provides exact single-agent distances to each goal,
        # which are used as admissible low-level heuristics.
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

        # Once temporal constraints expire, their history cannot affect an
        # optimal suffix. Share exact suffixes across low-level calls in this
        # solve. The problem's graph is fixed; goals and objective are also
        # represented in the key. SOC requires the full settled-agent mask.
        self._timeless_suffix_cache: Dict[
            Tuple[str, MetaAgent, JointConfig, JointConfig, int],
            _CachedTimelessResult,
        ] = {}
        self._timeless_suffix_calls = 0
        self._timeless_suffix_cache_hits = 0
        self._timeless_suffix_cache_misses = 0
        self._timeless_suffix_expansions_saved = 0

        # Meta-agent membership is immutable. Cache its deterministic tuple
        # representation because singleton membership is queried throughout
        # conflict detection, low-level search, and loop detection.
        self._agents_tuple_cache: Dict[MetaAgent, Tuple[int, ...]] = {}

    def timed_out(self, deadline: Optional[float]) -> bool:
        """Return whether the optional absolute performance-counter deadline passed."""
        return deadline is not None and time.perf_counter() >= deadline

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        """Build the reverse adjacency list used by backward BFS."""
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
        """Return the cached stable agent ordering of meta-agent ``m``."""
        cached = self._agents_tuple_cache.get(m)
        if cached is None:
            cached = tuple(sorted(m))
            self._agents_tuple_cache[m] = cached
        return cached

    def _q_start(self, m: MetaAgent) -> JointConfig:
        """Return the joint start configuration of meta-agent ``m``."""
        return tuple(self.starts[a] for a in self._agents_of(m))

    def _q_goal(self, m: MetaAgent) -> JointConfig:
        """Return the joint goal configuration of meta-agent ``m``."""
        return tuple(self.goals[a] for a in self._agents_of(m))

    @staticmethod
    def _loc_internal(path: InternalPath, t: int) -> Hashable:
        """Return the path location at ``t``, extending the final location forever."""
        return path[t] if t < len(path) else path[-1]

    def _internal_goal(self, m: MetaAgent) -> Hashable:
        """Return the goal in the internal singleton or joint representation."""
        if len(m) == 1:
            return self.goals[next(iter(m))]
        return self._q_goal(m)

    def _max_final_time(self, Pi: Dict[MetaAgent, InternalPath]) -> int:
        """Return the latest explicit final time among the current paths."""
        return max((len(path) - 1 for path in Pi.values()), default=0)

    def delta(self, m: MetaAgent, q: JointConfig, q_next: JointConfig) -> int:
        """Return an additive transition cost for non-SOC objectives."""
        if self.objective == "makespan":
            return 1

        if self.objective == "sum_of_loss":
            q_goal = self._q_goal(m)
            return sum(
                0 if q[i] == q_goal[i] and q_next[i] == q_goal[i] else 1
                for i in range(len(q))
            )

        raise ValueError("SOC uses the settlement-state low-level search.")

    def _single_agent_transition_cost(
        self,
        agent: int,
        source: Vertex,
        target: Vertex,
    ) -> int:
        """Return the additive cost for a singleton non-SOC transition."""
        if self.objective == "makespan":
            return 1

        if self.objective == "sum_of_loss":
            goal = self.goals[agent]
            return 0 if source == goal and target == goal else 1

        raise ValueError("SOC uses the settlement-state low-level search.")

    def path_cost(self, m: MetaAgent, path: JointPath) -> int:
        """Return the cost of a public joint-format path."""
        if self.objective == "SOC":
            q_goal = self._q_goal(m)
            total = 0
            for i in range(len(q_goal)):
                last_non_goal = max(
                    (t for t, q in enumerate(path) if q[i] != q_goal[i]),
                    default=-1,
                )
                if last_non_goal >= 0:
                    total += last_non_goal + 1
            return total

        return sum(
            self.delta(m, path[i], path[i + 1])
            for i in range(len(path) - 1)
        )

    def solution_cost(self, Pi: Dict[MetaAgent, JointPath]) -> int:
        """Return the cost of a public joint-format solution."""
        if not Pi:
            return 0

        if self.objective in {"SOC", "sum_of_loss"}:
            return sum(self.path_cost(m, path) for m, path in Pi.items())

        if self.objective == "makespan":
            return max(len(path) - 1 for path in Pi.values())

        raise ValueError(f"Unknown objective: {self.objective}")

    def _internal_path_cost(
        self,
        m: MetaAgent,
        path: InternalPath,
    ) -> int:
        """Return path cost for the hybrid internal representation.

        Singleton paths store vertices directly to avoid one-element tuples;
        merged paths store joint configurations in deterministic agent order.
        """
        if len(m) == 1:
            agent = next(iter(m))
            goal = self.goals[agent]

            if self.objective == "SOC":
                last_non_goal = max(
                    (t for t, vertex in enumerate(path) if vertex != goal),
                    default=-1,
                )
                return 0 if last_non_goal < 0 else last_non_goal + 1

            if self.objective == "sum_of_loss":
                return sum(
                    0 if path[i] == goal and path[i + 1] == goal else 1
                    for i in range(len(path) - 1)
                )

            if self.objective == "makespan":
                return len(path) - 1

            raise ValueError(f"Unknown objective: {self.objective}")

        joint_path = path
        if self.objective == "SOC":
            q_goal = self._q_goal(m)
            total = 0
            for i in range(len(q_goal)):
                last_non_goal = max(
                    (t for t, q in enumerate(joint_path) if q[i] != q_goal[i]),
                    default=-1,
                )
                if last_non_goal >= 0:
                    total += last_non_goal + 1
            return total

        return sum(
            self.delta(m, joint_path[i], joint_path[i + 1])
            for i in range(len(joint_path) - 1)
        )

    def _internal_solution_cost(
        self,
        Pi: Dict[MetaAgent, InternalPath],
    ) -> int:
        """Return the objective value of the hybrid internal path set."""
        if not Pi:
            return 0

        if self.objective in {"SOC", "sum_of_loss"}:
            return sum(
                self._internal_path_cost(m, path)
                for m, path in Pi.items()
            )

        if self.objective == "makespan":
            return max(len(path) - 1 for path in Pi.values())

        raise ValueError(f"Unknown objective: {self.objective}")

    def _export_path(
        self,
        m: MetaAgent,
        path: InternalPath,
    ) -> JointPath:
        """Convert an internal singleton or joint path to public joint format."""
        if len(m) == 1:
            return [(vertex,) for vertex in path]
        return list(path)

    def _export_solution(
        self,
        Pi: Dict[MetaAgent, InternalPath],
    ) -> Dict[MetaAgent, JointPath]:
        """Convert every internal path to the public joint-path representation."""
        return {m: self._export_path(m, path) for m, path in Pi.items()}

    def heuristic(self, m: MetaAgent, q: JointConfig) -> int:
        """Estimate remaining cost from exact independent-agent distances."""
        agents = self._agents_of(m)

        if self.objective in {"SOC", "sum_of_loss"}:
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

    def _soc_heuristic(
        self,
        m: MetaAgent,
        q: JointConfig,
        settled_mask: int,
    ) -> int:
        """Estimate remaining SOC for agents not yet marked as settled."""
        agents = self._agents_of(m)
        return sum(
            self.dist_to_goal[a].get(q[i], 10**9)
            for i, a in enumerate(agents)
            if not (settled_mask >> i) & 1
        )

    def _settlement_masks(
        self,
        m: MetaAgent,
        q: JointConfig,
        settled_mask: int,
    ) -> Iterator[int]:
        """Yield zero-time updates that settle agents currently at their goals.

        A settled agent is forced to wait at its goal forever. Enumerating
        nonempty subsets lets SOC choose which currently eligible agents become
        permanent goal occupants before the next time-advancing move.
        """
        q_goal = self._q_goal(m)
        settleable = 0
        for i, vertex in enumerate(q):
            if vertex == q_goal[i] and not (settled_mask >> i) & 1:
                settleable |= 1 << i

        # Enumerate every nonempty subset of the settleable bits.
        subset = settleable
        while subset:
            yield settled_mask | subset
            subset = (subset - 1) & settleable

    @staticmethod
    def _relevant_constraints(
        m: MetaAgent,
        C: FrozenSet[Constraint],
    ) -> FrozenSet[Constraint]:
        """Return only constraints that can affect ``m``."""
        return frozenset(c for c in C if c.agent in m)

    def _agent_path_views(
        self,
        Pi: Dict[MetaAgent, InternalPath],
    ) -> Dict[int, Tuple[InternalPath, int, bool]]:
        """Build constant-time per-agent views into singleton and joint paths."""
        views: Dict[int, Tuple[InternalPath, int, bool]] = {}
        for meta_agent, path in Pi.items():
            agents = self._agents_of(meta_agent)
            if len(agents) == 1:
                views[agents[0]] = (path, 0, True)
                continue
            for local_i, agent in enumerate(agents):
                views[agent] = (path, local_i, False)
        return views

    @staticmethod
    def _view_loc(
        view: Tuple[InternalPath, int, bool],
        t: int,
    ) -> Vertex:
        """Return one agent location through its precomputed internal-path view."""
        path, local_i, singleton = view
        item = path[t] if t < len(path) else path[-1]
        return item if singleton else item[local_i]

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
        """Raise ``_SearchTimeout`` when the absolute deadline has passed."""
        if self.timed_out(deadline):
            raise _SearchTimeout

    def _joint_successors(
        self,
        q: JointConfig,
        constraint_index: Optional[_ConstraintIndex] = None,
        time_step: Optional[int] = None,
        forced_wait_mask: int = 0,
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
            """Periodically check the deadline during recursive generation."""
            nonlocal operations
            operations += 1
            # Checking periodically avoids a costly clock call for every tiny
            # operation while still interrupting a large Cartesian expansion.
            if operations % 128 == 0:
                self._check_deadline(deadline)

        def backtrack(local_i: int) -> Iterator[JointConfig]:
            """Assign one agent move and recursively complete the joint move."""
            checkpoint()

            if local_i == number_agents:
                yield tuple(assigned)  # type: ignore[arg-type]
                return

            source = q[local_i]
            if (forced_wait_mask >> local_i) & 1:
                choices = (source,)
            else:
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

    @staticmethod
    def _safe_terminal_indexed(
        q: JointConfig,
        t: int,
        index: _ConstraintIndex,
    ) -> bool:
        # CBS edge constraints represent non-wait traversals, so only future
        # vertex constraints can invalidate waiting forever at q.
        """Return whether waiting forever at ``q`` violates no future constraint."""
        for (local_i, constrained_time), vertices in index.vertex.items():
            if constrained_time >= t and q[local_i] in vertices:
                return False
        return True

    def _single_agent_shortest_path_no_time(
        self,
        agent: int,
        start: Vertex,
        goal: Vertex,
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[SinglePath], int, str]:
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
                return vertex_path, expansions, "success"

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
    ) -> Tuple[Optional[SinglePath], int, str]:
        """Direct constrained A* using raw singleton vertex paths."""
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

        best_path: Optional[SinglePath] = None
        best_cost = 10**18
        expansions = 0

        def reconstruct(state: Tuple[Vertex, int]) -> SinglePath:
            """Reconstruct a timed singleton path from parent pointers."""
            vertex_path: SinglePath = []
            current: Optional[Tuple[Vertex, int]] = state
            while current is not None:
                vertex_path.append(current[0])
                current = parent[current]
            vertex_path.reverse()
            return vertex_path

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
                            suffix[i],
                            suffix[i + 1],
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

    def _reconstruct_soc_timed_path(
        self,
        state: Tuple[JointConfig, int, int],
        parent: Dict[
            Tuple[JointConfig, int, int],
            Optional[Tuple[Tuple[JointConfig, int, int], bool]],
        ],
    ) -> JointPath:
        """Reconstruct an SOC path while omitting zero-time settlement updates."""
        path: JointPath = []
        current = state
        while True:
            previous = parent[current]
            if previous is None:
                path.append(current[0])
                break
            previous_state, advanced_time = previous
            if advanced_time:
                path.append(current[0])
            current = previous_state
        path.reverse()
        return path

    def _reconstruct_soc_timeless_path(
        self,
        state: Tuple[JointConfig, int],
        parent: Dict[
            Tuple[JointConfig, int],
            Optional[Tuple[Tuple[JointConfig, int], bool]],
        ],
    ) -> JointPath:
        """Reconstruct a timeless SOC suffix without settlement duplicates."""
        path: JointPath = []
        current = state
        while True:
            previous = parent[current]
            if previous is None:
                path.append(current[0])
                break
            previous_state, advanced_time = previous
            if advanced_time:
                path.append(current[0])
            current = previous_state
        path.reverse()
        return path

    def _soc_shortest_path_no_time(
        self,
        m: MetaAgent,
        q_start: JointConfig,
        settled_mask: int,
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, int, str]:
        """Reuse an exact SOC suffix, including its settled-agent mask."""
        if self.timed_out(deadline):
            return None, 0, 0, "timeout"
        self._timeless_suffix_calls += 1
        key = (self.objective, m, q_start, self._q_goal(m), settled_mask)
        cached = self._timeless_suffix_cache.get(key)
        if cached is not None:
            self._timeless_suffix_cache_hits += 1
            self._timeless_suffix_expansions_saved += cached.expansions
            path = list(cached.path) if cached.path is not None else None
            return path, cached.cost, 0, cached.status

        self._timeless_suffix_cache_misses += 1
        path, cost, expansions, status = self._soc_shortest_path_no_time_uncached(
            m, q_start, settled_mask, deadline
        )
        if status in {"success", "fail"}:
            self._timeless_suffix_cache[key] = _CachedTimelessResult(
                tuple(path) if path is not None else None,
                status, cost, expansions,
            )
        return path, cost, expansions, status

    def _soc_shortest_path_no_time_uncached(
        self,
        m: MetaAgent,
        q_start: JointConfig,
        settled_mask: int,
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, int, str]:
        """Optimal SOC suffix search in the finite (configuration, mask) graph."""
        number_agents = len(m)
        all_settled = (1 << number_agents) - 1
        h_start = self._soc_heuristic(m, q_start, settled_mask)
        if h_start >= 10**9:
            return None, 0, 0, "fail"

        start = (q_start, settled_mask)
        counter = itertools.count()
        open_list = [(h_start, h_start, 0, next(counter), start)]
        best_g = {start: 0}
        parent: Dict[
            Tuple[JointConfig, int],
            Optional[Tuple[Tuple[JointConfig, int], bool]],
        ] = {start: None}
        expansions = 0

        try:
            while open_list:
                self._check_deadline(deadline)
                _f, _h, g, _tie, state = heapq.heappop(open_list)
                q, mask = state
                if g != best_g.get(state):
                    continue

                expansions += 1
                if mask == all_settled:
                    path = self._reconstruct_soc_timeless_path(state, parent)
                    return path, g, expansions, "success"

                for new_mask in self._settlement_masks(m, q, mask):
                    next_state = (q, new_mask)
                    if g >= best_g.get(next_state, 10**18):
                        continue
                    best_g[next_state] = g
                    parent[next_state] = (state, False)
                    h = self._soc_heuristic(m, q, new_mask)
                    heapq.heappush(
                        open_list,
                        (g + h, h, g, next(counter), next_state),
                    )

                step_cost = number_agents - mask.bit_count()
                for q_next in self._joint_successors(
                    q,
                    forced_wait_mask=mask,
                    deadline=deadline,
                ):
                    next_state = (q_next, mask)
                    new_g = g + step_cost
                    if new_g >= best_g.get(next_state, 10**18):
                        continue
                    best_g[next_state] = new_g
                    parent[next_state] = (state, True)
                    h = self._soc_heuristic(m, q_next, mask)
                    heapq.heappush(
                        open_list,
                        (new_g + h, h, new_g, next(counter), next_state),
                    )
        except _SearchTimeout:
            return None, 0, expansions, "timeout"

        return None, 0, expansions, "fail"

    def _soc_low_level_search_uncached(
        self,
        m: MetaAgent,
        C: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, str]:
        """Optimal constrained low-level search for standard SOC."""
        q_start = self._q_start(m)
        number_agents = len(m)
        all_settled = (1 << number_agents) - 1
        index = self._compile_constraints(m, C)

        for local_i, source in enumerate(q_start):
            if source in index.vertex.get((local_i, 0), frozenset()):
                return None, 0, "fail"

        start = (q_start, 0, 0)
        h_start = self._soc_heuristic(m, q_start, 0)
        if h_start >= 10**9:
            return None, 0, "fail"

        counter = itertools.count()
        open_list = [(h_start, h_start, 0, next(counter), start)]
        best_g = {start: 0}
        parent: Dict[
            Tuple[JointConfig, int, int],
            Optional[Tuple[Tuple[JointConfig, int, int], bool]],
        ] = {start: None}
        best_path: Optional[JointPath] = None
        best_cost = 10**18
        expansions = 0

        try:
            while open_list:
                self._check_deadline(deadline)
                f, _h, g, _tie, state = heapq.heappop(open_list)
                q, t, mask = state
                if g != best_g.get(state):
                    continue

                if best_path is not None and best_cost <= f:
                    return best_path, expansions, "success"

                expansions += 1
                if mask == all_settled and self._safe_terminal_indexed(
                    q, t, index
                ):
                    path = self._reconstruct_soc_timed_path(state, parent)
                    return path, expansions, "success"

                if index.latest_time < t:
                    suffix, suffix_cost, suffix_expansions, status = (
                        self._soc_shortest_path_no_time(
                            m,
                            q,
                            mask,
                            deadline,
                        )
                    )
                    expansions += suffix_expansions
                    if status == "timeout":
                        return None, expansions, "timeout"
                    if suffix is not None:
                        prefix = self._reconstruct_soc_timed_path(state, parent)
                        candidate = prefix + suffix[1:]
                        candidate_cost = g + suffix_cost
                        if candidate_cost < best_cost:
                            best_path = candidate
                            best_cost = candidate_cost
                    continue

                for new_mask in self._settlement_masks(m, q, mask):
                    next_state = (q, t, new_mask)
                    if g >= best_g.get(next_state, 10**18):
                        continue
                    best_g[next_state] = g
                    parent[next_state] = (state, False)
                    h = self._soc_heuristic(m, q, new_mask)
                    heapq.heappush(
                        open_list,
                        (g + h, h, g, next(counter), next_state),
                    )

                step_cost = number_agents - mask.bit_count()
                for q_next in self._joint_successors(
                    q,
                    constraint_index=index,
                    time_step=t,
                    forced_wait_mask=mask,
                    deadline=deadline,
                ):
                    next_state = (q_next, t + 1, mask)
                    new_g = g + step_cost
                    if new_g >= best_g.get(next_state, 10**18):
                        continue
                    best_g[next_state] = new_g
                    parent[next_state] = (state, True)
                    h = self._soc_heuristic(m, q_next, mask)
                    heapq.heappush(
                        open_list,
                        (new_g + h, h, new_g, next(counter), next_state),
                    )
        except _SearchTimeout:
            return None, expansions, "timeout"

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
        """Reuse exact timeless joint suffixes for sum of loss or makespan."""
        if self.timed_out(deadline):
            return None, 0, "timeout"
        self._timeless_suffix_calls += 1
        key = (self.objective, m, q_start, q_goal, -1)
        cached = self._timeless_suffix_cache.get(key)
        if cached is not None:
            self._timeless_suffix_cache_hits += 1
            self._timeless_suffix_expansions_saved += cached.expansions
            path = list(cached.path) if cached.path is not None else None
            return path, 0, cached.status

        self._timeless_suffix_cache_misses += 1
        path, expansions, status = self._shortest_path_no_time_uncached(
            m, q_start, q_goal, deadline
        )
        if status in {"success", "fail"}:
            self._timeless_suffix_cache[key] = _CachedTimelessResult(
                tuple(path) if path is not None else None,
                status, 0, expansions,
            )
        return path, expansions, status

    def _shortest_path_no_time_uncached(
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
    ) -> Tuple[Optional[InternalPath], int, str]:
        """Run the direct singleton search or the generic joint search.

        Singleton meta-agents use the same direct low-level A* structure as
        optimized CBS. Joint configurations and recursive successor generation
        are used only after agents have actually been merged.
        """
        if self.objective == "SOC":
            path, expansions, status = self._soc_low_level_search_uncached(
                m, C, deadline
            )
            if path is not None and len(m) == 1:
                return [config[0] for config in path], expansions, status
            return path, expansions, status

        if len(m) == 1:
            return self._single_agent_low_level_search_uncached(
                m, C, deadline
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
            """Reconstruct a timed joint path from parent pointers."""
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
                        c = g + self._internal_path_cost(m, rho)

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
    ) -> Tuple[Optional[InternalPath], int, str, bool]:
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
        exported = None if path is None else self._export_path(m, path)
        return exported, expansions, status

    def find_first_conflict(
        self,
        Pi: Dict[MetaAgent, InternalPath],
    ) -> Optional[Conflict]:
        """Return the earliest vertex or edge-swap conflict in ``Pi``.

        Per timestep, hash maps index occupied vertices and directed moves, so
        conflict detection takes O(Tn) rather than comparing every agent pair.
        Singleton paths are accessed directly; merged paths use local indices.
        """
        views = self._agent_path_views(Pi)
        final_time = max(
            (len(path) - 1 for path, _index, _singleton in views.values()),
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
        """Create the branch constraint for agent ``a`` from conflict ``chi``."""
        if chi.kind == "vertex":
            return Constraint.vertex(a, chi.vertex, chi.time)

        if chi.kind == "edge":
            if a == chi.a1:
                return Constraint.edge(a, chi.u1, chi.v1, chi.time)

            if a == chi.a2:
                return Constraint.edge(a, chi.u2, chi.v2, chi.time)

        raise ValueError("Agent is not involved in the conflict.")

    @staticmethod
    def spatial_conflict_signature(conflict: Conflict) -> ConflictSignature:
        """Identify the individual agents and spatial conflict, ignoring time.

        Normalize agent ordering without ordering vertices (which may be
        arbitrary hashable objects). Preserve each agent's directed edge.
        """
        a1, a2 = conflict.a1, conflict.a2
        if conflict.kind == "vertex":
            return ("vertex", min(a1, a2), max(a1, a2), conflict.vertex)
        if conflict.kind == "edge":
            e1 = (a1, conflict.u1, conflict.v1)
            e2 = (a2, conflict.u2, conflict.v2)
            if a1 > a2:
                e1, e2 = e2, e1
            return ("edge", e1, e2)
        raise ValueError(f"Unknown conflict type: {conflict.kind!r}")

    def detect_joint_loop(
        self,
        Pi: Dict[MetaAgent, InternalPath],
        M: FrozenSet[MetaAgent],
        conflict: Conflict,
        earliest_time: int = 0,
    ) -> FrozenSet[MetaAgent]:
        """Return the selected conflicting pair if it repeats before conflict.

        The caller supplies the earliest conflict in Pi. A vertex conflict
        at t excludes configuration t; an edge swap starting at t includes
        configuration t, but excludes t+1 (the conflicting transition).
        The existing path accessor extends completed paths by goal waiting.

        Start at the earliest recorded split time for this same spatial
        signature. Keep the minimum recorded time, not the latest occurrence:
        on an infinite fixed-partition branch a recurring signature must
        reach unbounded times, so this interval eventually exceeds its finite
        pair-configuration space. Waiting repetitions remain eligible.
        """
        m1 = next(m for m in M if conflict.a1 in m)
        m2 = next(m for m in M if conflict.a2 in m)
        if m1 == m2:
            raise ValueError("Conflict within an internally collision-free meta-agent")

        if conflict.kind == "vertex":
            last_time = conflict.time - 1
        elif conflict.kind == "edge":
            last_time = conflict.time
        else:
            raise ValueError(f"Unknown conflict type: {conflict.kind!r}")

        if last_time <= earliest_time:
            return frozenset()

        path1, path2 = Pi[m1], Pi[m2]
        seen = set()
        for t in range(earliest_time, last_time + 1):
            config = (
                self._loc_internal(path1, t),
                self._loc_internal(path2, t),
            )
            if config in seen:
                return frozenset((m1, m2))
            seen.add(config)

        return frozenset()

    def count_conflicts(
        self,
        Pi: Dict[MetaAgent, InternalPath],
        deadline: Optional[float] = None,
        stop_at: Optional[int] = None,
    ) -> int:
        """Count pairwise vertex and swap events through the final path time.

        Extend shorter paths by goal waiting. Internally valid meta-agent
        paths have no internal conflicts, so these are inter-group events.
        Each triple occupancy contributes three pairwise vertex conflicts.
        With stop_at, return early once a candidate cannot strictly improve
        on the parent's count. A return below stop_at is always the exact count.
        """
        views = self._agent_path_views(Pi)
        last_time = max((len(path) - 1 for path, _i, _s in views.values()), default=0)
        total = 0
        for t in range(last_time + 1):
            if self.timed_out(deadline):
                raise _SearchTimeout
            occupied: Dict[Vertex, int] = {}
            moves: Dict[Tuple[Vertex, Vertex], int] = {}
            for agent in self.agents:
                view = views[agent]
                source = self._view_loc(view, t)
                count = occupied.get(source, 0)
                total += count
                occupied[source] = count + 1
                if t < last_time:
                    target = self._view_loc(view, t + 1)
                    if source != target:
                        total += moves.get((target, source), 0)
                        move = (source, target)
                        moves[move] = moves.get(move, 0) + 1
                if stop_at is not None and total >= stop_at:
                    return total
        return total

    def solve(self, verbose: bool = False):
        """Run CBS-Star and return ``(solution, statistics)``.

        ``merges`` counts attempted merge operations, including those whose
        joint replanning fails or times out. In restart mode these are global
        partition changes; in local mode they are branch-local attempts and
        their total across the tree may exceed len(agents) - 1. ``restarts``
        counts successfully constructed replacement roots (zero in local
        mode). Joint searches are counted separately. All work counters
        accumulate across the entire solve. In local mode, final_partition
        describes the returned solution, or is None if no solution is returned.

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
        self._timeless_suffix_cache.clear()
        self._timeless_suffix_calls = 0
        self._timeless_suffix_cache_hits = 0
        self._timeless_suffix_cache_misses = 0
        self._timeless_suffix_expansions_saved = 0

        partition = frozenset(frozenset([a]) for a in self.agents)
        root_C = frozenset()
        root_Pi: Dict[MetaAgent, InternalPath] = {}

        # High-level statistics.
        ct_expansions = 0
        generated = 0
        merges = 0
        restarts = 0
        discarded_ct_nodes = 0
        merge_replan_successes = 0
        merge_replan_failures = 0
        unconstrained_recheck_calls = 0
        unconstrained_recheck_successes = 0
        unconstrained_recheck_infeasible = 0
        unconstrained_recheck_time_sec = 0.0
        merge_sizes: List[int] = []
        max_meta_agent_size = max((len(m) for m in partition), default=0)
        merge_history: List[Dict[str, object]] = []
        bypass_attempts = 0
        bypass_successes = 0
        bypass_merge_deferrals = 0
        merge_opportunities = 0
        bypass_dead_end_prunes = 0
        bypass_conflict_count_calls = 0
        bypass_conflict_count_time_sec = 0.0
        bypass_low_level_calls = 0
        bypass_low_level_expansions = 0
        bypass_low_level_time_sec = 0.0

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
        joint_low_level_cache_hits = 0
        joint_low_level_cache_misses = 0
        joint_low_level_time_sec = 0.0
        uncached_joint_low_level_time_sec = 0.0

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
        ) -> Tuple[Optional[InternalPath], str]:
            """Run one low-level search and update phase-specific statistics."""
            nonlocal low_level_calls
            nonlocal low_level_expansions
            nonlocal low_level_time_sec
            nonlocal low_level_cache_hits
            nonlocal low_level_cache_misses
            nonlocal singleton_low_level_calls
            nonlocal singleton_low_level_expansions
            nonlocal joint_low_level_calls
            nonlocal joint_low_level_expansions
            nonlocal joint_low_level_cache_hits
            nonlocal joint_low_level_cache_misses
            nonlocal joint_low_level_time_sec
            nonlocal uncached_joint_low_level_time_sec
            nonlocal root_low_level_calls
            nonlocal root_low_level_expansions
            nonlocal root_low_level_time_sec
            nonlocal conflict_low_level_calls
            nonlocal conflict_low_level_expansions
            nonlocal conflict_low_level_time_sec
            nonlocal merge_low_level_calls
            nonlocal merge_low_level_expansions
            nonlocal merge_low_level_time_sec
            nonlocal bypass_low_level_calls
            nonlocal bypass_low_level_expansions
            nonlocal bypass_low_level_time_sec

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
                joint_low_level_time_sec += elapsed
                if cache_hit:
                    joint_low_level_cache_hits += 1
                else:
                    joint_low_level_cache_misses += 1
                    uncached_joint_low_level_time_sec += elapsed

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
            elif phase == "bypass":
                bypass_low_level_calls += 1
                bypass_low_level_expansions += expansions
                bypass_low_level_time_sec += elapsed
            else:
                raise ValueError(f"Unknown low-level phase: {phase}")

            return path, status

        def counted_conflicts(
            Pi: Dict[MetaAgent, InternalPath],
            stop_at: Optional[int] = None,
        ) -> int:
            nonlocal bypass_conflict_count_calls
            nonlocal bypass_conflict_count_time_sec
            started = time.perf_counter()
            bypass_conflict_count_calls += 1
            try:
                return self.count_conflicts(Pi, deadline, stop_at)
            finally:
                bypass_conflict_count_time_sec += time.perf_counter() - started

        def make_info(
            status: str,
            solution_partition: Optional[FrozenSet[MetaAgent]] = None,
        ) -> Dict[str, object]:
            """Build one consistent statistics dictionary for every exit."""
            return {
                "status": status,
                "objective": self.objective,
                "merge_and_restart": self.merge_and_restart,
                "merge_policy": (
                    "anchored_recurring_pair_restart_bypass_suffix_cache"
                    if self.merge_and_restart
                    else "anchored_recurring_pair_local_bypass_suffix_cache"
                ),
                # High-level work.
                "ct_expansions": ct_expansions,
                "high_level_expansions": ct_expansions,
                "generated": generated,
                "merges": merges,
                "restarts": restarts,
                "discarded_ct_nodes": discarded_ct_nodes,
                "final_partition": (
                    sorted(sorted(m) for m in solution_partition)
                    if solution_partition is not None
                    else sorted(sorted(m) for m in partition)
                    if self.merge_and_restart
                    else None
                ),
                "merge_history": [dict(event) for event in merge_history],
                "merge_replan_successes": merge_replan_successes,
                "merge_replan_failures": merge_replan_failures,
                "unconstrained_recheck_calls": unconstrained_recheck_calls,
                "unconstrained_recheck_successes": unconstrained_recheck_successes,
                "unconstrained_recheck_infeasible": unconstrained_recheck_infeasible,
                "unconstrained_recheck_time_sec": unconstrained_recheck_time_sec,
                "merge_sizes": list(merge_sizes),
                "max_meta_agent_size": max_meta_agent_size,
                "bypass_attempts": bypass_attempts,
                "bypass_successes": bypass_successes,
                "bypass_merge_deferrals": bypass_merge_deferrals,
                "merge_opportunities": merge_opportunities,
                "bypass_dead_end_prunes": bypass_dead_end_prunes,
                "bypass_low_level_calls": bypass_low_level_calls,
                "bypass_low_level_expansions": bypass_low_level_expansions,
                "bypass_low_level_time_sec": bypass_low_level_time_sec,
                "bypass_conflict_count_calls": bypass_conflict_count_calls,
                "bypass_conflict_count_time_sec": bypass_conflict_count_time_sec,
                # Low-level work.
                "low_level_calls": low_level_calls,
                "low_level_expansions": low_level_expansions,
                "low_level_time_sec": low_level_time_sec,
                "low_level_cache_hits": low_level_cache_hits,
                "low_level_cache_misses": low_level_cache_misses,
                "low_level_cache_entries": len(self._low_level_cache),
                "timeless_suffix_calls": self._timeless_suffix_calls,
                "timeless_suffix_cache_hits": self._timeless_suffix_cache_hits,
                "timeless_suffix_cache_misses": self._timeless_suffix_cache_misses,
                "timeless_suffix_cache_entries": len(self._timeless_suffix_cache),
                "timeless_suffix_expansions_saved": self._timeless_suffix_expansions_saved,
                "singleton_low_level_calls": singleton_low_level_calls,
                "singleton_low_level_expansions": (
                    singleton_low_level_expansions
                ),
                "joint_low_level_calls": joint_low_level_calls,
                "joint_low_level_expansions": joint_low_level_expansions,
                "joint_low_level_cache_hits": joint_low_level_cache_hits,
                "joint_low_level_cache_misses": joint_low_level_cache_misses,
                "joint_low_level_time_sec": joint_low_level_time_sec,
                "uncached_joint_low_level_time_sec": (
                    uncached_joint_low_level_time_sec
                ),
                "conflict_detection_calls": conflict_detection_calls,
                "conflict_detection_time_sec": conflict_detection_time_sec,
                "loop_detection_calls": loop_detection_calls,
                "loop_detection_time_sec": loop_detection_time_sec,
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

        # Root node: plan singleton meta-agents in deterministic agent order.
        for agent in self.agents:
            if self.timed_out(deadline):
                return None, make_info("timeout")

            m = frozenset({agent})
            path, status = run_low_level(m, root_C, "root")

            if status == "timeout":
                return None, make_info("timeout")

            if path is None:
                return None, make_info("no_solution_at_root")

            root_Pi[m] = path

        root = CTNode(
            M=partition,
            C=root_C,
            Pi=root_Pi,
            cost=self._internal_solution_cost(root_Pi),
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

            # Return a conflict-free solution first. Otherwise, only the
            # earliest conflicting pair can trigger a prefix-loop merge.
            conflict_detection_calls += 1
            detection_started = time.perf_counter()
            chi = self.find_first_conflict(N.Pi)
            conflict_detection_time_sec += (
                time.perf_counter() - detection_started
            )

            if self.timed_out(deadline):
                return None, make_info("timeout")

            if chi is None:
                info = make_info("solution", N.M)
                info["final_cost"] = N.cost
                info["optimal"] = True
                return self._export_solution(N.Pi), info

            # Require a strictly later occurrence of a spatial conflict
            # already selected on this branch. A repeat at the same time
            # is not sufficient. No history from sibling branches is used.
            signature = self.spatial_conflict_signature(chi)
            earlier_time = N.conflict_history.get(signature)
            recurring = earlier_time is not None and earlier_time < chi.time

            S = frozenset()
            if recurring:
                loop_detection_calls += 1
                detection_started = time.perf_counter()
                S = self.detect_joint_loop(N.Pi, N.M, chi, earlier_time)
                loop_detection_time_sec += (
                    time.perf_counter() - detection_started
                )

            if self.timed_out(deadline):
                return None, make_info("timeout")

            # Try a same-cost path repair before either branching or merging.
            # Trial constraints guide a low-level search; they MUST NOT be
            # retained if its path is adopted at N. A successful repair keeps
            # all earlier split history, without adding a new split event.
            if len(S) == 2:
                merge_opportunities += 1
            bypass_attempts += 1
            try:
                old_conflicts = counted_conflicts(N.Pi)
            except _SearchTimeout:
                return None, make_info("timeout")
            bypassed = False
            failed_children = 0
            for agent in (chi.a1, chi.a2):
                if self.timed_out(deadline):
                    return None, make_info("timeout")
                constraint = self.constraint_from_conflict(chi, agent)
                group = next(m for m in N.M if agent in m)
                alternative, status = run_low_level(
                    group, N.C | {constraint}, "bypass"
                )
                if status == "timeout":
                    return None, make_info("timeout")
                if alternative is None:
                    failed_children += 1
                    continue
                # Use the true per-group objective, including free goal
                # waits for sum_of_loss. Keeping individual group optima
                # is also a conservative, safe bypass rule for makespan.
                if self._internal_path_cost(group, alternative) != self._internal_path_cost(group, N.Pi[group]):
                    continue
                candidate = dict(N.Pi)
                candidate[group] = alternative
                try:
                    new_conflicts = counted_conflicts(candidate, old_conflicts)
                except _SearchTimeout:
                    return None, make_info("timeout")
                if new_conflicts >= old_conflicts:
                    continue
                repaired = CTNode(
                    M=N.M, C=N.C, Pi=candidate, cost=N.cost,
                    m_new=group, conflict_history=N.conflict_history,
                )
                # This is a replacement for the already minimum-cost
                # node. Process it before other equal-cost nodes; strict
                # conflict-count decrease bounds consecutive bypasses.
                heapq.heappush(OPEN, (repaired.cost, -next(counter), repaired))
                generated += 1
                bypass_successes += 1
                if len(S) == 2:
                    bypass_merge_deferrals += 1
                bypassed = True
                if verbose:
                    log.append(
                        f"  helpful bypass: group={sorted(group)}, "
                        f"conflicts={old_conflicts}->{new_conflicts}; keep |C|={len(N.C)}"
                    )
                break
            if bypassed:
                continue
            if failed_children == 2:
                # The ordinary CBS children cover every valid solution
                # under N.C. Both complete searches failed, so prune only
                # this constraint region and retain other OPEN nodes.
                bypass_dead_end_prunes += 1
                if verbose:
                    log.append("  both bypass trial children infeasible; prune CT branch")
                continue
            if self.timed_out(deadline):
                return None, make_info("timeout")

            if len(S) == 2 and not self.merge_and_restart:
                # Coarsen only this node's partition. Other live CT nodes
                # retain their own constraints, paths, and partitions.
                merged = frozenset().union(*S)
                new_M = (N.M - S) | {merged}
                merges += 1
                merge_sizes.append(len(merged))
                max_meta_agent_size = max(max_meta_agent_size, len(merged))
                event: Dict[str, object] = {
                    "merge_number": merges,
                    "groups_before": sorted(sorted(m) for m in S),
                    "merged_group": sorted(merged),
                    "partition_after": sorted(sorted(m) for m in new_M),
                    "conflict_kind": chi.kind,
                    "conflict_time": chi.time,
                    "earlier_conflict_time": earlier_time,
                    "ct_expansions": ct_expansions,
                    "discarded_ct_nodes": 0,
                    "status": "planning",
                }
                merge_history.append(event)

                # Keep all constraints, including constraints on agents that
                # now belong to the same meta-agent. Dropping constraints
                # would change the region represented by this CT node.
                new_path, status = run_low_level(merged, N.C, "merge")
                if status == "timeout":
                    event["status"] = "timeout"
                    return None, make_info("timeout")
                if new_path is None:
                    # This failure certifies only the current CT region.
                    # The original algorithm also checks the same group with
                    # no CBS constraints: failure there rules out every global
                    # solution. The ordinary cache reuses completed rechecks.
                    merge_replan_failures += 1
                    event["status"] = "infeasible"
                    unconstrained_recheck_calls += 1
                    recheck_started = time.perf_counter()
                    unconstrained, recheck_status = run_low_level(
                        merged, root_C, "merge"
                    )
                    unconstrained_recheck_time_sec += (
                        time.perf_counter() - recheck_started
                    )
                    if recheck_status == "timeout":
                        event["status"] = "unconstrained_recheck_timeout"
                        return None, make_info("timeout")
                    if unconstrained is None:
                        unconstrained_recheck_infeasible += 1
                        event["status"] = "unconstrained_infeasible"
                        info = make_info("no_solution")
                        info["optimal"] = True
                        return None, info
                    unconstrained_recheck_successes += 1
                    if verbose:
                        log.append(f"  local merge {sorted(merged)} infeasible; prune branch")
                    continue

                merge_replan_successes += 1
                new_Pi = {m: path for m, path in N.Pi.items() if m not in S}
                new_Pi[merged] = new_path
                child = CTNode(
                    M=new_M,
                    C=N.C,
                    Pi=new_Pi,
                    cost=self._internal_solution_cost(new_Pi),
                    m_new=merged,
                    # Reset history for the new fixed-partition segment.
                    conflict_history={},
                )
                heapq.heappush(OPEN, (child.cost, next(counter), child))
                generated += 1
                event["status"] = "merged"
                if verbose:
                    log.append(
                        f"  recurring conflict {chi} (earlier time={earlier_time}); "
                        f"prefix loop; local merge {event['groups_before']} -> "
                        f"{sorted(merged)}, keep |C|={len(N.C)}, cost={child.cost}"
                    )
                continue

            if len(S) == 2:
                merged = frozenset().union(*S)
                # Every live node belongs to the current global partition.
                # Commit the coarsening once, before planning the new root.
                # It is never rolled back or repeated in sibling branches.
                partition = (partition - S) | {merged}
                merges += 1
                merge_sizes.append(len(merged))
                max_meta_agent_size = max(max_meta_agent_size, len(merged))

                # Old CT constraints are branch-specific. Keeping any of them
                # while discarding their siblings could remove valid solutions.
                # Restart with EMPTY constraints and optimal paths from the
                # ORIGINAL starts, retaining only the global grouping and cache.
                discarded = len(OPEN)
                discarded_ct_nodes += discarded
                OPEN.clear()
                event: Dict[str, object] = {
                    "merge_number": merges,
                    "groups_before": sorted(sorted(m) for m in S),
                    "merged_group": sorted(merged),
                    "partition_after": sorted(sorted(m) for m in partition),
                    "conflict_kind": chi.kind,
                    "conflict_time": chi.time,
                    "earlier_conflict_time": earlier_time,
                    "ct_expansions": ct_expansions,
                    "discarded_ct_nodes": discarded,
                    "status": "planning",
                }
                merge_history.append(event)

                new_path, status = run_low_level(merged, root_C, "merge")
                if status == "timeout":
                    event["status"] = "timeout"
                    return None, make_info("timeout")
                if new_path is None:
                    merge_replan_failures += 1
                    event["status"] = "infeasible"
                    # Failure without CBS constraints is a certificate for the
                    # whole problem: any global plan would project to a valid
                    # plan for this merged group.
                    info = make_info("no_solution")
                    info["optimal"] = True
                    return None, info

                merge_replan_successes += 1
                new_Pi: Dict[MetaAgent, InternalPath] = {merged: new_path}
                for m in sorted(partition - {merged}, key=self._agents_of):
                    if self.timed_out(deadline):
                        event["status"] = "timeout"
                        return None, make_info("timeout")
                    # Each unchanged group already has an empty-constraint
                    # result in the safe cache. Do not reuse its constrained
                    # path from N.Pi, even if that path happens to be feasible.
                    path, status = run_low_level(m, root_C, "root")
                    if status == "timeout":
                        event["status"] = "timeout"
                        return None, make_info("timeout")
                    if path is None:
                        event["status"] = "infeasible"
                        info = make_info("no_solution")
                        info["optimal"] = True
                        return None, info
                    new_Pi[m] = path

                if self.timed_out(deadline):
                    event["status"] = "timeout"
                    return None, make_info("timeout")
                root = CTNode(
                    M=partition,
                    C=root_C,
                    Pi=new_Pi,
                    cost=self._internal_solution_cost(new_Pi),
                    m_new=None,
                    conflict_history={},
                )
                heapq.heappush(OPEN, (root.cost, next(counter), root))
                generated += 1
                restarts += 1
                event["status"] = "restarted"
                if verbose:
                    log.append(
                        f"  recurring conflict {chi} (earlier time={earlier_time}); "
                        f"prefix loop; global merge {event['groups_before']} -> "
                        f"{sorted(merged)}; restart {restarts}, cost={root.cost}"
                    )
                continue

            # One or both merge conditions failed: split as in CBS.
            # Keep the minimum time for this signature so a later occurrence
            # can be recognized even when intervening conflict times decrease.
            # Copy only on change; both children may safely share the result.
            child_history = N.conflict_history
            if earlier_time is None or chi.time < earlier_time:
                child_history = dict(N.conflict_history)
                child_history[signature] = chi.time
            if verbose:
                log.append(f"  conflict: {chi}; recurring={recurring}")

            for a in (chi.a1, chi.a2):
                if self.timed_out(deadline):
                    return None, make_info("timeout")

                c = self.constraint_from_conflict(chi, a)

                if c in N.C:
                    continue

                child_C = N.C | {c}
                child_Pi = dict(N.Pi)

                m_a = next(m for m in N.M if a in m)
                old_path = N.Pi[m_a]

                new_path, status = run_low_level(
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
                    - self._internal_path_cost(m_a, old_path)
                    + self._internal_path_cost(m_a, new_path)
                    if self.objective in {"SOC", "sum_of_loss"}
                    else self._internal_solution_cost(child_Pi)
                )
                child = CTNode(
                    M=N.M,
                    C=child_C,
                    Pi=child_Pi,
                    cost=child_cost,
                    m_new=m_a,
                    conflict_history=child_history,
                )

                heapq.heappush(OPEN, (child.cost, next(counter), child))
                generated += 1

        info = make_info("no_solution")
        info["optimal"] = True
        return None, info
