from __future__ import annotations

"""
CBS-Star implementation for SOC MAPF.

Public interface
----------------

    solver = CBSStar(
        graph=graph,
        starts=starts,
        goals=goals,
        objective="SOC",
        max_runtime_sec=30.0,
    )

    solution, info = solver.solve()
"""

from collections import deque
from dataclasses import dataclass
from typing import (
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import heapq
import itertools
import time


# ============================================================
# Public types
# ============================================================

Vertex = Hashable
MetaAgent = FrozenSet[int]
JointConfig = Tuple[Vertex, ...]
JointPath = List[JointConfig]


@dataclass(frozen=True)
class Constraint:
    kind: str
    agent: int
    time: int
    u: Vertex
    v: Optional[Vertex] = None

    @staticmethod
    def vertex(agent: int, vertex: Vertex, time_step: int) -> "Constraint":
        return Constraint(kind="vertex", agent=agent, time=time_step, u=vertex)

    @staticmethod
    def edge(agent: int, source: Vertex, target: Vertex, time_step: int) -> "Constraint":
        return Constraint(kind="edge", agent=agent, time=time_step, u=source, v=target)


@dataclass(frozen=True)
class Conflict:
    kind: str
    a1: int
    a2: int
    time: int

    vertex: Optional[Vertex] = None

    u1: Optional[Vertex] = None
    v1: Optional[Vertex] = None
    u2: Optional[Vertex] = None
    v2: Optional[Vertex] = None


# ============================================================
# Internal types
# ============================================================

class _SearchTimeout(Exception):
    """Raised internally to abort deeply nested operations."""


@dataclass(frozen=True)
class _ConstraintIndex:
    latest_time: int

    # Keys are (local_agent_index, time).
    vertex: Dict[Tuple[int, int], FrozenSet[Vertex]]
    edge: Dict[
        Tuple[int, int],
        FrozenSet[Tuple[Vertex, Vertex]],
    ]


@dataclass(frozen=True)
class _CachedLowLevelResult:
    path: Optional[Tuple[JointConfig, ...]]
    status: str


@dataclass(frozen=True)
class _ConflictEvaluation:
    conflict: Conflict

    # 0 = cardinal, 1 = semi-cardinal, 2 = non-cardinal.
    rank: int

    # agent, constraint, meta-agent, new path, status
    children: Tuple[
        Tuple[int, Constraint, MetaAgent, Optional[JointPath], str],
        ...,
    ]


@dataclass
class _CTNode:
    M: FrozenSet[MetaAgent]
    C: FrozenSet[Constraint]
    Pi: Dict[MetaAgent, JointPath]
    path_costs: Dict[MetaAgent, int]
    cost: int
    conflicts: Tuple[Conflict, ...]

    h_cardinal: int = 0
    cardinal_count: int = 0

    # Most recently replanned or merged meta-agent
    m_new: Optional[MetaAgent] = None

    # Calculated before insertion into OPEN and reused after popping
    selected_evaluation: Optional[_ConflictEvaluation] = None


# ============================================================
# CBS-Star
# ============================================================

class CBSStar:
    """
    Optimal and complete solver for sum of costs.

    The implementation combines:

    * CBS constraint-tree search;
    * loop-triggered meta-agent merging;
    * CAT tie-breaking for singleton low-level searches;
    * cardinal-conflict prioritization;
    * a safe same-cost bypass;
    * an admissible cardinal-conflict matching lower bound;
    * reliable deadline propagation.

    Currently only SOC is supported because the CT-cost and cardinality logic
    in this implementation is specifically defined for sum of costs. Merging
    retains accumulated CT constraints, and OPEN may use cost plus the optional
    admissible cardinal-matching lower bound.
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "SOC",
        max_runtime_sec: Optional[float] = None,
        *,
        use_cat: bool = True,
        use_cardinal_priority: bool = True,
        use_bypass: bool = True,
        use_high_level_matching_heuristic: bool = True,
        max_conflicts_to_classify: Optional[int] = 16,
        deadline_check_interval: int = 128,
    ):
        normalized_objective = objective.upper()

        if normalized_objective != "SOC":
            raise ValueError(
                "This CBSStar implementation currently supports only SOC."
            )

        if set(starts) != set(goals):
            raise ValueError(
                "starts and goals must contain exactly the same agent IDs."
            )

        if max_runtime_sec is not None and max_runtime_sec <= 0:
            raise ValueError("max_runtime_sec must be positive or None.")

        if max_conflicts_to_classify is not None and max_conflicts_to_classify <= 0:
            raise ValueError("max_conflicts_to_classify must be positive or None.")

        if deadline_check_interval <= 0:
            raise ValueError("deadline_check_interval must be positive.")

        self.graph: Dict[Vertex, List[Vertex]] = {
            vertex: list(dict.fromkeys(neighbors))
            for vertex, neighbors in graph.items()
        }

        self.starts = dict(starts)
        self.goals = dict(goals)
        self.agents = tuple(sorted(self.starts))
        self.objective = normalized_objective
        self.max_runtime_sec = max_runtime_sec

        self.use_cat = use_cat
        self.use_cardinal_priority = use_cardinal_priority
        self.use_bypass = use_bypass
        self.use_high_level_matching_heuristic = use_high_level_matching_heuristic
        self.max_conflicts_to_classify = max_conflicts_to_classify
        self.deadline_check_interval = deadline_check_interval

        self.vertices: Set[Vertex] = set(self.graph)

        for neighbors in self.graph.values():
            self.vertices.update(neighbors)

        for vertex in self.vertices:
            self.graph.setdefault(vertex, [])

        for agent in self.agents:
            if self.starts[agent] not in self.vertices:
                raise ValueError(f"Start of agent {agent} is not in the graph.")

            if self.goals[agent] not in self.vertices:
                raise ValueError(f"Goal of agent {agent} is not in the graph.")

        if len(set(self.starts.values())) != len(self.starts):
            raise ValueError("Agent starts must be distinct.")

        if len(set(self.goals.values())) != len(self.goals):
            raise ValueError("Agent goals must be distinct.")

        # Distance preprocessing performs periodic deadline checks, so this
        # attribute must exist before the distance tables are constructed.
        self._active_deadline: Optional[float] = None

        self.reverse_graph = self._build_reverse_graph()

        self.dist_to_goal: Dict[int, Dict[Vertex, int]] = {
            agent: self._compute_distances_to_goal(self.goals[agent])
            for agent in self.agents
        }

        self._agents_cache: Dict[MetaAgent, Tuple[int, ...],] = {}

        self._start_cache: Dict[
            MetaAgent,
            JointConfig,
        ] = {}

        self._goal_cache: Dict[
            MetaAgent,
            JointConfig,
        ] = {}

        self._constraint_index_cache: Dict[
            Tuple[MetaAgent, FrozenSet[Constraint]],
            _ConstraintIndex,
        ] = {}

        self._low_level_cache: Dict[
            Tuple[MetaAgent, FrozenSet[Constraint]],
            _CachedLowLevelResult,
        ] = {}

        self._cat_low_level_cache: Dict[
            Tuple[
                MetaAgent,
                FrozenSet[Constraint],
                Tuple[
                    Tuple[
                        int,
                        Tuple[Vertex, ...],
                    ],
                    ...,
                ],
            ],
            _CachedLowLevelResult,
        ] = {}

    # ========================================================
    # Deadline handling
    # ========================================================

    @staticmethod
    def _deadline_passed(
        deadline: Optional[float],
    ) -> bool:
        return deadline is not None and time.perf_counter() >= deadline

    def timed_out(
        self,
        deadline: Optional[float],
    ) -> bool:
        return self._deadline_passed(deadline)

    def _check_deadline(self) -> None:
        if self._deadline_passed(self._active_deadline):
            raise _SearchTimeout

    def _periodic_deadline_check(
        self,
        counter: int,
    ) -> None:
        if (
            counter
            % self.deadline_check_interval
            == 0
        ):
            self._check_deadline()

    # ========================================================
    # Basic graph and state helpers
    # ========================================================

    def _build_reverse_graph(
        self,
    ) -> Dict[Vertex, List[Vertex]]:
        reverse: Dict[Vertex, List[Vertex]] = {
            vertex: []
            for vertex in self.vertices
        }

        for source, neighbors in self.graph.items():
            for target in neighbors:
                reverse.setdefault(target, []).append(source)

        return reverse

    def _compute_distances_to_goal(
        self,
        goal: Vertex,
    ) -> Dict[Vertex, int]:
        distances = {goal: 0}
        queue = deque([goal])
        operations = 0

        while queue:
            vertex = queue.popleft()

            for predecessor in self.reverse_graph.get(
                vertex,
                (),
            ):
                operations += 1

                if (
                    self._active_deadline is not None
                    and operations
                    % self.deadline_check_interval
                    == 0
                ):
                    self._check_deadline()

                if predecessor in distances:
                    continue

                distances[predecessor] = (
                    distances[vertex] + 1
                )
                queue.append(predecessor)

        return distances

    def _agents_of(
        self,
        meta_agent: MetaAgent,
    ) -> Tuple[int, ...]:
        cached = self._agents_cache.get(meta_agent)

        if cached is None:
            cached = tuple(sorted(meta_agent))
            self._agents_cache[meta_agent] = cached

        return cached

    def _q_start(
        self,
        meta_agent: MetaAgent,
    ) -> JointConfig:
        cached = self._start_cache.get(meta_agent)

        if cached is None:
            cached = tuple(
                self.starts[agent]
                for agent in self._agents_of(meta_agent)
            )
            self._start_cache[meta_agent] = cached

        return cached

    def _q_goal(
        self,
        meta_agent: MetaAgent,
    ) -> JointConfig:
        cached = self._goal_cache.get(meta_agent)

        if cached is None:
            cached = tuple(
                self.goals[agent]
                for agent in self._agents_of(meta_agent)
            )
            self._goal_cache[meta_agent] = cached

        return cached

    @staticmethod
    def _path_loc(
        path: Sequence[Vertex],
        time_step: int,
    ) -> Vertex:
        if time_step < len(path):
            return path[time_step]

        return path[-1]

    @staticmethod
    def _loc_meta(
        path: JointPath,
        time_step: int,
    ) -> JointConfig:
        if time_step < len(path):
            return path[time_step]

        return path[-1]

    @staticmethod
    def _max_final_time(
        paths: Dict[MetaAgent, JointPath],
    ) -> int:
        return max(
            (len(path) - 1 for path in paths.values()),
            default=0,
        )

    def _agent_paths(
        self,
        Pi: Dict[MetaAgent, JointPath],
    ) -> Dict[int, List[Vertex]]:
        result: Dict[int, List[Vertex]] = {}

        for meta_agent, joint_path in Pi.items():
            agents = self._agents_of(meta_agent)

            for local_index, agent in enumerate(agents):
                result[agent] = [
                    config[local_index]
                    for config in joint_path
                ]

        return result

    # ========================================================
    # Costs and heuristics
    # ========================================================

    @staticmethod
    def _active_step_cost(
        number_agents: int,
        finished_mask: int,
    ) -> int:
        """Return the exact SOC cost of one transition from this state."""
        return number_agents - finished_mask.bit_count()

    @staticmethod
    def _finished_masks_for_config(
        q_goal: JointConfig,
        q: JointConfig,
        base_mask: int = 0,
    ) -> Iterator[int]:
        """
        Enumerate all valid supersets of ``base_mask`` at configuration ``q``.

        A finished agent must be at its goal. Any unfinished agent currently at
        its goal may either remain active (allowing a later departure) or commit
        to staying at the goal permanently.
        """
        goal_mask = 0

        for local_index, (vertex, goal) in enumerate(zip(q, q_goal)):
            if vertex == goal:
                goal_mask |= 1 << local_index

        if base_mask & ~goal_mask:
            return

        optional_bits = [
            1 << local_index
            for local_index in range(len(q))
            if (
                goal_mask & (1 << local_index)
                and not base_mask & (1 << local_index)
            )
        ]

        for subset_code in range(1 << len(optional_bits)):
            mask = base_mask

            for bit_index, bit in enumerate(optional_bits):
                if subset_code & (1 << bit_index):
                    mask |= bit

            yield mask

    def delta(
        self,
        meta_agent: MetaAgent,
        q: JointConfig,
        q_next: JointConfig,
        finished_mask: int = 0,
    ) -> int:
        """
        Return a transition cost when the current finished mask is known.

        True SOC is not Markovian in ``(q, q_next)`` alone: a goal-to-goal wait
        costs one when the agent may later leave, but zero after it has committed
        to remain at the goal. Low-level searches therefore carry this mask.
        """
        q_goal = self._q_goal(meta_agent)

        if len(q) != len(q_goal) or len(q_next) != len(q_goal):
            raise ValueError("Joint configurations have the wrong dimension.")

        for local_index in range(len(q)):
            if finished_mask & (1 << local_index):
                if (
                    q[local_index] != q_goal[local_index]
                    or q_next[local_index] != q_goal[local_index]
                ):
                    raise ValueError(
                        "A finished agent must remain at its goal."
                    )

        return self._active_step_cost(len(q), finished_mask)

    def path_cost(
        self,
        meta_agent: MetaAgent,
        path: JointPath,
    ) -> int:
        """
        Return true sum of costs using permanent arrival times.

        For each agent, the cost is the first time from which it remains at its
        goal forever. Since returned paths are implicitly extended by waiting at
        their final configuration, this equals one plus the final non-goal time.
        """
        if not path:
            raise ValueError("A path must contain at least one configuration.")

        q_goal = self._q_goal(meta_agent)

        if any(len(config) != len(q_goal) for config in path):
            raise ValueError("Joint path configurations have inconsistent size.")

        if path[-1] != q_goal:
            raise ValueError("A finite solution path must end at the joint goal.")

        total = 0

        for local_index, goal in enumerate(q_goal):
            permanent_arrival = 0

            for time_step, config in enumerate(path):
                if config[local_index] != goal:
                    permanent_arrival = time_step + 1

            total += permanent_arrival

        return total

    def solution_cost(
        self,
        Pi: Dict[MetaAgent, JointPath],
    ) -> int:
        return sum(
            self.path_cost(meta_agent, path)
            for meta_agent, path in Pi.items()
        )

    def heuristic(
        self,
        meta_agent: MetaAgent,
        q: JointConfig,
        finished_mask: int = 0,
    ) -> int:
        """SIC lower bound for agents that have not permanently finished."""
        agents = self._agents_of(meta_agent)
        total = 0

        for local_index, agent in enumerate(agents):
            if finished_mask & (1 << local_index):
                continue

            distance = self.dist_to_goal[agent].get(q[local_index])

            if distance is None:
                return 10**12

            total += distance

        return total

    # ========================================================
    # Constraints
    # ========================================================

    @staticmethod
    def _relevant_constraints(
        meta_agent: MetaAgent,
        constraints: FrozenSet[Constraint],
    ) -> FrozenSet[Constraint]:
        return frozenset(
            constraint
            for constraint in constraints
            if constraint.agent in meta_agent
        )

    def _compile_constraints(
        self,
        meta_agent: MetaAgent,
        constraints: FrozenSet[Constraint],
    ) -> _ConstraintIndex:
        key = (meta_agent, constraints)
        cached = self._constraint_index_cache.get(key)

        if cached is not None:
            return cached

        agents = self._agents_of(meta_agent)
        local_index = {
            agent: index
            for index, agent in enumerate(agents)
        }

        vertex_constraints: Dict[
            Tuple[int, int],
            Set[Vertex],
        ] = {}

        edge_constraints: Dict[
            Tuple[int, int],
            Set[Tuple[Vertex, Vertex]],
        ] = {}

        latest_time = -1

        for constraint in constraints:
            self._check_deadline()

            if constraint.agent not in local_index:
                continue

            index = local_index[constraint.agent]
            latest_time = max(
                latest_time,
                constraint.time,
            )

            if constraint.kind == "vertex":
                vertex_constraints.setdefault(
                    (index, constraint.time),
                    set(),
                ).add(constraint.u)

            elif constraint.kind == "edge":
                if constraint.v is None:
                    raise ValueError(
                        "Edge constraint is missing its target."
                    )

                edge_constraints.setdefault(
                    (index, constraint.time),
                    set(),
                ).add((constraint.u, constraint.v))

            else:
                raise ValueError(
                    f"Unknown constraint kind: {constraint.kind}"
                )

        result = _ConstraintIndex(
            latest_time=latest_time,
            vertex={
                key_: frozenset(values)
                for key_, values
                in vertex_constraints.items()
            },
            edge={
                key_: frozenset(values)
                for key_, values
                in edge_constraints.items()
            },
        )

        self._constraint_index_cache[key] = result
        return result

    @staticmethod
    def _violates_start_constraint(
        q_start: JointConfig,
        index: _ConstraintIndex,
    ) -> bool:
        return any(
            q_start[local_index]
            in index.vertex.get(
                (local_index, 0),
                frozenset(),
            )
            for local_index in range(len(q_start))
        )

    @staticmethod
    def _safe_terminal(
        q: JointConfig,
        time_step: int,
        index: _ConstraintIndex,
    ) -> bool:
        for (
            local_index,
            constrained_time,
        ), vertices in index.vertex.items():
            if (
                constrained_time >= time_step
                and q[local_index] in vertices
            ):
                return False

        for (
            local_index,
            constrained_time,
        ), edges in index.edge.items():
            if (
                constrained_time >= time_step
                and (
                    q[local_index],
                    q[local_index],
                ) in edges
            ):
                return False

        return True

    # ========================================================
    # Deadline-aware joint successor generation
    # ========================================================

    def _joint_successors(
        self,
        q: JointConfig,
        q_goal: JointConfig,
        index: Optional[_ConstraintIndex] = None,
        time_step: Optional[int] = None,
        finished_mask: int = 0,
    ) -> Iterator[JointConfig]:
        number_agents = len(q)

        partial: List[Optional[Vertex]] = [None] * number_agents
        occupied: Set[Vertex] = set()
        operations = 0

        def checkpoint() -> None:
            nonlocal operations
            operations += 1
            self._periodic_deadline_check(operations)

        def backtrack(local_agent: int) -> Iterator[JointConfig]:
            checkpoint()

            if local_agent == number_agents:
                self._check_deadline()
                yield tuple(partial)  # type: ignore[arg-type]
                return

            source = q[local_agent]
            goal = q_goal[local_agent]
            is_finished = bool(finished_mask & (1 << local_agent))

            if is_finished:
                if source != goal:
                    return
                choices = [goal]
            else:
                choices = list(
                    dict.fromkeys((source, *self.graph[source]))
                )

                # Only a tie-breaking order; no move is removed.
                choices.sort(
                    key=lambda target: (
                        target != goal,
                        target == source,
                        repr(target),
                    )
                )

            for target in choices:
                checkpoint()

                if target in occupied:
                    continue

                has_swap = False

                for previous in range(local_agent):
                    if (
                        partial[previous] == source
                        and target == q[previous]
                        and target != source
                    ):
                        has_swap = True
                        break

                if has_swap:
                    continue

                if index is not None and time_step is not None:
                    if target in index.vertex.get(
                        (local_agent, time_step + 1),
                        frozenset(),
                    ):
                        continue

                    if (source, target) in index.edge.get(
                        (local_agent, time_step),
                        frozenset(),
                    ):
                        continue

                partial[local_agent] = target
                occupied.add(target)

                yield from backtrack(local_agent + 1)

                occupied.remove(target)
                partial[local_agent] = None

        self._check_deadline()
        yield from backtrack(0)

    # ========================================================
    # Static joint A*
    # ========================================================

    def _shortest_path_no_time_state(
        self,
        meta_agent: MetaAgent,
        q_start: JointConfig,
        q_goal: JointConfig,
        finished_mask: Optional[int],
    ) -> Tuple[Optional[JointPath], int, int, str]:
        """Finite joint A* over ``(configuration, finished_mask)`` states."""
        number_agents = len(q_start)
        all_finished = (1 << number_agents) - 1
        counter = itertools.count()
        OPEN = []
        best: Dict[Tuple[JointConfig, int], int] = {}
        parent: Dict[
            Tuple[JointConfig, int],
            Optional[Tuple[JointConfig, int]],
        ] = {}

        if finished_mask is None:
            initial_masks = self._finished_masks_for_config(
                q_goal,
                q_start,
                0,
            )
        else:
            initial_masks = iter((finished_mask,))

        for initial_mask in initial_masks:
            if any(
                initial_mask & (1 << local_index)
                and q_start[local_index] != q_goal[local_index]
                for local_index in range(number_agents)
            ):
                continue

            h_start = self.heuristic(
                meta_agent,
                q_start,
                initial_mask,
            )

            if h_start >= 10**12:
                continue

            state = (q_start, initial_mask)
            best[state] = 0
            parent[state] = None
            heapq.heappush(
                OPEN,
                (
                    h_start,
                    h_start,
                    0,
                    next(counter),
                    q_start,
                    initial_mask,
                ),
            )

        if not OPEN:
            return None, 0, 0, "fail"

        expansions = 0

        try:
            while OPEN:
                self._check_deadline()

                (
                    _f,
                    _h,
                    g,
                    _tie,
                    q,
                    mask,
                ) = heapq.heappop(OPEN)

                state = (q, mask)

                if g != best.get(state):
                    continue

                expansions += 1

                if q == q_goal and mask == all_finished:
                    path: JointPath = []
                    current: Optional[Tuple[JointConfig, int]] = state

                    while current is not None:
                        path.append(current[0])
                        current = parent[current]

                    path.reverse()
                    return path, g, expansions, "success"

                step_cost = self._active_step_cost(number_agents, mask)

                for successor in self._joint_successors(
                    q,
                    q_goal,
                    finished_mask=mask,
                ):
                    for next_mask in self._finished_masks_for_config(
                        q_goal,
                        successor,
                        mask,
                    ):
                        next_state = (successor, next_mask)
                        new_g = g + step_cost

                        if new_g >= best.get(next_state, 10**18):
                            continue

                        best[next_state] = new_g
                        parent[next_state] = state

                        h = self.heuristic(
                            meta_agent,
                            successor,
                            next_mask,
                        )

                        heapq.heappush(
                            OPEN,
                            (
                                new_g + h,
                                h,
                                new_g,
                                next(counter),
                                successor,
                                next_mask,
                            ),
                        )

        except _SearchTimeout:
            return None, 0, expansions, "timeout"

        return None, 0, expansions, "fail"

    def shortest_path_no_time(
        self,
        meta_agent: MetaAgent,
        q_start: JointConfig,
        q_goal: JointConfig,
    ) -> Tuple[Optional[JointPath], int, str]:
        """Compatibility wrapper that chooses optimal initial commitments."""
        path, _cost, expansions, status = self._shortest_path_no_time_state(
            meta_agent,
            q_start,
            q_goal,
            finished_mask=None,
        )
        return path, expansions, status

    # ========================================================
    # CAT-guided singleton low-level A*
    # ========================================================

    def _cat_signature(
        self,
        Pi: Dict[MetaAgent, JointPath],
        excluded: MetaAgent,
    ) -> Tuple[
        Tuple[int, Tuple[Vertex, ...]],
        ...,
    ]:
        paths = self._agent_paths(Pi)

        return tuple(
            (
                agent,
                tuple(paths[agent]),
            )
            for agent in self.agents
            if (
                agent not in excluded
                and agent in paths
            )
        )

    def _cat_penalty(
        self,
        cat_paths: Dict[int, List[Vertex]],
        source: Vertex,
        target: Vertex,
        time_step: int,
    ) -> int:
        penalty = 0
        operations = 0

        for path in cat_paths.values():
            operations += 1
            self._periodic_deadline_check(operations)

            other_now = self._path_loc(
                path,
                time_step,
            )
            other_next = self._path_loc(
                path,
                time_step + 1,
            )

            if target == other_next:
                penalty += 1

            if (
                source == other_next
                and target == other_now
                and source != target
            ):
                penalty += 1

        return penalty

    def _singleton_low_level(
        self,
        meta_agent: MetaAgent,
        constraints: FrozenSet[Constraint],
        cat_paths: Optional[
            Dict[int, List[Vertex]]
        ] = None,
    ) -> Tuple[
        Optional[JointPath],
        int,
        str,
    ]:
        agent = self._agents_of(meta_agent)[0]
        start = self.starts[agent]
        goal = self.goals[agent]

        index = self._compile_constraints(
            meta_agent,
            constraints,
        )

        if start in index.vertex.get(
            (0, 0),
            frozenset(),
        ):
            return None, 0, "fail"

        h_start = self.dist_to_goal[agent].get(
            start
        )

        if h_start is None:
            return None, 0, "fail"

        counter = itertools.count()

        # f, CAT cost, h, -g, tie, vertex, time
        OPEN = [
            (
                h_start,
                0,
                h_start,
                0,
                next(counter),
                start,
                0,
            )
        ]

        # state -> (g, CAT cost)
        best: Dict[
            Tuple[Vertex, int],
            Tuple[int, int],
        ] = {
            (start, 0): (0, 0),
        }

        parent: Dict[
            Tuple[Vertex, int],
            Optional[Tuple[Vertex, int]],
        ] = {
            (start, 0): None,
        }

        expansions = 0

        try:
            while OPEN:
                self._check_deadline()

                (
                    _f,
                    cat_cost,
                    _h,
                    negative_g,
                    _tie,
                    vertex,
                    time_step,
                ) = heapq.heappop(OPEN)

                g = -negative_g
                state = (vertex, time_step)

                if best.get(state) != (
                    g,
                    cat_cost,
                ):
                    continue

                expansions += 1

                if (
                    vertex == goal
                    and self._safe_terminal(
                        (vertex,),
                        time_step,
                        index,
                    )
                ):
                    configs: JointPath = []
                    current: Optional[
                        Tuple[Vertex, int]
                    ] = state

                    while current is not None:
                        configs.append((current[0],))
                        current = parent[current]

                    configs.reverse()
                    return configs, expansions, "success"

                if time_step > index.latest_time:
                    prefix: JointPath = []
                    current_state: Optional[
                        Tuple[Vertex, int]
                    ] = state

                    while current_state is not None:
                        prefix.append(
                            (current_state[0],)
                        )
                        current_state = parent[
                            current_state
                        ]

                    prefix.reverse()

                    suffix: JointPath = [(vertex,)]
                    current_vertex = vertex
                    current_time = time_step

                    distances = self.dist_to_goal[agent]

                    while current_vertex != goal:
                        self._check_deadline()

                        distance = distances.get(
                            current_vertex
                        )

                        if distance is None:
                            return (
                                None,
                                expansions,
                                "fail",
                            )

                        candidates = [
                            neighbor
                            for neighbor
                            in self.graph[current_vertex]
                            if distances.get(neighbor)
                            == distance - 1
                        ]

                        if not candidates:
                            return (
                                None,
                                expansions,
                                "fail",
                            )

                        candidates.sort(
                            key=lambda target: (
                                self._cat_penalty(
                                    cat_paths or {},
                                    current_vertex,
                                    target,
                                    current_time,
                                ),
                                repr(target),
                            )
                        )

                        next_vertex = candidates[0]
                        suffix.append((next_vertex,))

                        current_vertex = next_vertex
                        current_time += 1

                    return (
                        prefix + suffix[1:],
                        expansions,
                        "success",
                    )

                choices = list(
                    dict.fromkeys(
                        (
                            vertex,
                            *self.graph[vertex],
                        )
                    )
                )

                choices.sort(
                    key=lambda target: (
                        self.dist_to_goal[agent].get(
                            target,
                            10**12,
                        ),
                        target == vertex,
                        repr(target),
                    )
                )

                for target in choices:
                    self._check_deadline()

                    if target in index.vertex.get(
                        (0, time_step + 1),
                        frozenset(),
                    ):
                        continue

                    if (vertex, target) in index.edge.get(
                        (0, time_step),
                        frozenset(),
                    ):
                        continue

                    next_time = time_step + 1

                    # Until the search certifies permanent arrival, every
                    # elapsed step contributes one to this agent's SOC—even a
                    # temporary goal-to-goal wait before a later departure.
                    new_g = g + 1

                    new_cat_cost = (
                        cat_cost
                        + self._cat_penalty(
                            cat_paths or {},
                            vertex,
                            target,
                            time_step,
                        )
                    )

                    next_state = (
                        target,
                        next_time,
                    )

                    previous = best.get(next_state)

                    if (
                        previous is not None
                        and previous
                        <= (new_g, new_cat_cost)
                    ):
                        continue

                    best[next_state] = (
                        new_g,
                        new_cat_cost,
                    )
                    parent[next_state] = state

                    h = self.dist_to_goal[
                        agent
                    ].get(
                        target,
                        10**12,
                    )

                    heapq.heappush(
                        OPEN,
                        (
                            new_g + h,
                            new_cat_cost,
                            h,
                            -new_g,
                            next(counter),
                            target,
                            next_time,
                        ),
                    )

        except _SearchTimeout:
            return None, expansions, "timeout"

        return None, expansions, "fail"

    # ========================================================
    # Merged-agent time-expanded low-level A*
    # ========================================================

    def _multi_agent_low_level(
        self,
        meta_agent: MetaAgent,
        constraints: FrozenSet[Constraint],
    ) -> Tuple[Optional[JointPath], int, str]:
        q_start = self._q_start(meta_agent)
        q_goal = self._q_goal(meta_agent)
        number_agents = len(q_start)
        all_finished = (1 << number_agents) - 1

        index = self._compile_constraints(meta_agent, constraints)

        if self._violates_start_constraint(q_start, index):
            return None, 0, "fail"

        counter = itertools.count()
        OPEN = []

        best: Dict[Tuple[JointConfig, int, int], int] = {}
        parent: Dict[
            Tuple[JointConfig, int, int],
            Optional[Tuple[JointConfig, int, int]],
        ] = {}

        for initial_mask in self._finished_masks_for_config(
            q_goal,
            q_start,
            0,
        ):
            h_start = self.heuristic(
                meta_agent,
                q_start,
                initial_mask,
            )

            if h_start >= 10**12:
                continue

            state = (q_start, 0, initial_mask)
            best[state] = 0
            parent[state] = None
            heapq.heappush(
                OPEN,
                (
                    h_start,
                    h_start,
                    0,
                    next(counter),
                    q_start,
                    0,
                    initial_mask,
                ),
            )

        if not OPEN:
            return None, 0, "fail"

        best_solution: Optional[JointPath] = None
        best_solution_cost = 10**18
        expansions = 0

        def reconstruct(
            state: Tuple[JointConfig, int, int],
        ) -> JointPath:
            path: JointPath = []
            current: Optional[Tuple[JointConfig, int, int]] = state

            while current is not None:
                path.append(current[0])
                current = parent[current]

            path.reverse()
            return path

        try:
            while OPEN:
                self._check_deadline()

                (
                    f_value,
                    _h,
                    g,
                    _tie,
                    q,
                    time_step,
                    mask,
                ) = heapq.heappop(OPEN)

                state = (q, time_step, mask)

                if g != best.get(state):
                    continue

                if (
                    best_solution is not None
                    and best_solution_cost <= f_value
                ):
                    return best_solution, expansions, "success"

                expansions += 1

                if (
                    q == q_goal
                    and mask == all_finished
                    and self._safe_terminal(q, time_step, index)
                ):
                    return reconstruct(state), expansions, "success"

                if time_step > index.latest_time:
                    (
                        suffix,
                        suffix_cost,
                        suffix_expansions,
                        suffix_status,
                    ) = self._shortest_path_no_time_state(
                        meta_agent,
                        q,
                        q_goal,
                        finished_mask=mask,
                    )

                    expansions += suffix_expansions

                    if suffix_status == "timeout":
                        return None, expansions, "timeout"

                    if suffix is not None:
                        candidate_cost = g + suffix_cost

                        if candidate_cost < best_solution_cost:
                            prefix = reconstruct(state)
                            best_solution = prefix + suffix[1:]
                            best_solution_cost = candidate_cost

                    # The mask-augmented timeless state space is finite, so no
                    # unbounded time dimension is needed after constraints expire.
                    continue

                step_cost = self._active_step_cost(number_agents, mask)

                for successor in self._joint_successors(
                    q,
                    q_goal,
                    index,
                    time_step,
                    finished_mask=mask,
                ):
                    next_time = time_step + 1

                    for next_mask in self._finished_masks_for_config(
                        q_goal,
                        successor,
                        mask,
                    ):
                        next_state = (successor, next_time, next_mask)
                        new_g = g + step_cost

                        if new_g >= best.get(next_state, 10**18):
                            continue

                        best[next_state] = new_g
                        parent[next_state] = state

                        h = self.heuristic(
                            meta_agent,
                            successor,
                            next_mask,
                        )

                        heapq.heappush(
                            OPEN,
                            (
                                new_g + h,
                                h,
                                new_g,
                                next(counter),
                                successor,
                                next_time,
                                next_mask,
                            ),
                        )

        except _SearchTimeout:
            return None, expansions, "timeout"

        if best_solution is not None:
            return best_solution, expansions, "success"

        return None, expansions, "fail"

    # ========================================================
    # Low-level dispatch and caching
    # ========================================================

    def _low_level_with_context(
        self,
        meta_agent: MetaAgent,
        constraints: FrozenSet[Constraint],
        Pi_context: Optional[
            Dict[MetaAgent, JointPath]
        ] = None,
    ) -> Tuple[
        Optional[JointPath],
        int,
        str,
    ]:
        relevant = self._relevant_constraints(
            meta_agent,
            constraints,
        )

        if (
            len(meta_agent) == 1
            and self.use_cat
            and Pi_context is not None
        ):
            signature = self._cat_signature(
                Pi_context,
                meta_agent,
            )

            key = (
                meta_agent,
                relevant,
                signature,
            )

            cached = self._cat_low_level_cache.get(
                key
            )

            if cached is not None:
                path = (
                    list(cached.path)
                    if cached.path is not None
                    else None
                )
                return path, 0, cached.status

            cat_paths = {
                agent: path
                for agent, path
                in self._agent_paths(
                    Pi_context
                ).items()
                if agent not in meta_agent
            }

            path, expansions, status = (
                self._singleton_low_level(
                    meta_agent,
                    relevant,
                    cat_paths,
                )
            )

            if status != "timeout":
                self._cat_low_level_cache[key] = (
                    _CachedLowLevelResult(
                        path=(
                            tuple(path)
                            if path is not None
                            else None
                        ),
                        status=status,
                    )
                )

            return path, expansions, status

        cache_key = (
            meta_agent,
            relevant,
        )

        cached = self._low_level_cache.get(
            cache_key
        )

        if cached is not None:
            path = (
                list(cached.path)
                if cached.path is not None
                else None
            )
            return path, 0, cached.status

        if len(meta_agent) == 1:
            path, expansions, status = (
                self._singleton_low_level(
                    meta_agent,
                    relevant,
                )
            )
        else:
            path, expansions, status = (
                self._multi_agent_low_level(
                    meta_agent,
                    relevant,
                )
            )

        if status != "timeout":
            self._low_level_cache[cache_key] = (
                _CachedLowLevelResult(
                    path=(
                        tuple(path)
                        if path is not None
                        else None
                    ),
                    status=status,
                )
            )

        return path, expansions, status

    def low_level_search(
        self,
        meta_agent: MetaAgent,
        constraints: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[
        Optional[JointPath],
        int,
        str,
    ]:
        previous_deadline = self._active_deadline

        if deadline is not None:
            self._active_deadline = deadline

        try:
            return self._low_level_with_context(
                meta_agent,
                constraints,
            )
        finally:
            self._active_deadline = (
                previous_deadline
            )

    # ========================================================
    # Conflict detection
    # ========================================================

    def all_conflicts(
        self,
        Pi: Dict[MetaAgent, JointPath],
        M: FrozenSet[MetaAgent],
    ) -> Tuple[Conflict, ...]:
        del M  # Pi already defines the current partition.

        paths = self._agent_paths(Pi)

        final_time = max(
            (
                len(path) - 1
                for path in paths.values()
            ),
            default=0,
        )

        conflicts: List[Conflict] = []

        for time_step in range(final_time + 1):
            self._periodic_deadline_check(
                time_step
            )

            occupied: Dict[
                Vertex,
                List[int],
            ] = {}

            for agent in self.agents:
                vertex = self._path_loc(
                    paths[agent],
                    time_step,
                )

                occupied.setdefault(
                    vertex,
                    [],
                ).append(agent)

            for vertex, agents_here in occupied.items():
                if len(agents_here) < 2:
                    continue

                agents_here.sort()

                for first_index in range(
                    len(agents_here)
                ):
                    for second_index in range(
                        first_index + 1,
                        len(agents_here),
                    ):
                        conflicts.append(
                            Conflict(
                                kind="vertex",
                                a1=agents_here[
                                    first_index
                                ],
                                a2=agents_here[
                                    second_index
                                ],
                                time=time_step,
                                vertex=vertex,
                            )
                        )

            if time_step == final_time:
                continue

            traversed: Dict[
                Tuple[Vertex, Vertex],
                List[int],
            ] = {}

            for agent in self.agents:
                source = self._path_loc(
                    paths[agent],
                    time_step,
                )
                target = self._path_loc(
                    paths[agent],
                    time_step + 1,
                )

                if source == target:
                    continue

                traversed.setdefault(
                    (source, target),
                    [],
                ).append(agent)

            seen_pairs: Set[
                Tuple[int, int]
            ] = set()

            for (
                source,
                target,
            ), forward_agents in traversed.items():
                reverse_agents = traversed.get(
                    (target, source),
                    (),
                )

                for first_agent in forward_agents:
                    for second_agent in reverse_agents:
                        if first_agent == second_agent:
                            continue

                        a1, a2 = sorted(
                            (
                                first_agent,
                                second_agent,
                            )
                        )

                        if (a1, a2) in seen_pairs:
                            continue

                        seen_pairs.add((a1, a2))

                        if a1 == first_agent:
                            u1, v1 = source, target
                            u2, v2 = target, source
                        else:
                            u1, v1 = target, source
                            u2, v2 = source, target

                        conflicts.append(
                            Conflict(
                                kind="edge",
                                a1=a1,
                                a2=a2,
                                time=time_step,
                                u1=u1,
                                v1=v1,
                                u2=u2,
                                v2=v2,
                            )
                        )

        conflicts.sort(
            key=lambda conflict: (
                conflict.time,
                conflict.a1,
                conflict.a2,
                (
                    0
                    if conflict.kind == "vertex"
                    else 1
                ),
            )
        )

        return tuple(conflicts)

    def _incremental_conflicts(
        self,
        parent_conflicts: Sequence[Conflict],
        Pi: Dict[MetaAgent, JointPath],
        M: FrozenSet[MetaAgent],
        changed: MetaAgent,
    ) -> Tuple[Conflict, ...]:
        kept = [
            conflict
            for conflict in parent_conflicts
            if (
                conflict.a1 not in changed
                and conflict.a2 not in changed
            )
        ]

        paths = self._agent_paths(Pi)
        changed_agents = sorted(changed)

        outside_agents = [
            agent
            for agent in self.agents
            if agent not in changed
        ]

        final_time = max(
            (
                len(path) - 1
                for path in paths.values()
            ),
            default=0,
        )

        added: List[Conflict] = []

        for time_step in range(final_time + 1):
            self._periodic_deadline_check(
                time_step
            )

            outside_positions: Dict[
                Vertex,
                List[int],
            ] = {}

            for outside_agent in outside_agents:
                position = self._path_loc(
                    paths[outside_agent],
                    time_step,
                )

                outside_positions.setdefault(
                    position,
                    [],
                ).append(outside_agent)

            for changed_agent in changed_agents:
                position = self._path_loc(
                    paths[changed_agent],
                    time_step,
                )

                for outside_agent in (
                    outside_positions.get(
                        position,
                        (),
                    )
                ):
                    a1, a2 = sorted(
                        (
                            changed_agent,
                            outside_agent,
                        )
                    )

                    added.append(
                        Conflict(
                            kind="vertex",
                            a1=a1,
                            a2=a2,
                            time=time_step,
                            vertex=position,
                        )
                    )

            if time_step == final_time:
                continue

            outside_edges: Dict[
                Tuple[Vertex, Vertex],
                List[int],
            ] = {}

            for outside_agent in outside_agents:
                source = self._path_loc(
                    paths[outside_agent],
                    time_step,
                )
                target = self._path_loc(
                    paths[outside_agent],
                    time_step + 1,
                )

                if source == target:
                    continue

                outside_edges.setdefault(
                    (source, target),
                    [],
                ).append(outside_agent)

            for changed_agent in changed_agents:
                source = self._path_loc(
                    paths[changed_agent],
                    time_step,
                )
                target = self._path_loc(
                    paths[changed_agent],
                    time_step + 1,
                )

                if source == target:
                    continue

                for outside_agent in outside_edges.get(
                    (target, source),
                    (),
                ):
                    a1, a2 = sorted(
                        (
                            changed_agent,
                            outside_agent,
                        )
                    )

                    if a1 == changed_agent:
                        u1, v1 = source, target
                        u2, v2 = target, source
                    else:
                        u1, v1 = target, source
                        u2, v2 = source, target

                    added.append(
                        Conflict(
                            kind="edge",
                            a1=a1,
                            a2=a2,
                            time=time_step,
                            u1=u1,
                            v1=v1,
                            u2=u2,
                            v2=v2,
                        )
                    )

        combined = kept + added

        combined.sort(
            key=lambda conflict: (
                conflict.time,
                conflict.a1,
                conflict.a2,
                (
                    0
                    if conflict.kind == "vertex"
                    else 1
                ),
            )
        )

        # Conflict is frozen/hashable.
        return tuple(dict.fromkeys(combined))

    @staticmethod
    def constraint_from_conflict(
        conflict: Conflict,
        agent: int,
    ) -> Constraint:
        if conflict.kind == "vertex":
            if conflict.vertex is None:
                raise ValueError(
                    "Vertex conflict is missing its vertex."
                )

            return Constraint.vertex(
                agent,
                conflict.vertex,
                conflict.time,
            )

        if conflict.kind == "edge":
            if agent == conflict.a1:
                if (
                    conflict.u1 is None
                    or conflict.v1 is None
                ):
                    raise ValueError(
                        "Edge conflict is missing a1 edge."
                    )

                return Constraint.edge(
                    agent,
                    conflict.u1,
                    conflict.v1,
                    conflict.time,
                )

            if agent == conflict.a2:
                if (
                    conflict.u2 is None
                    or conflict.v2 is None
                ):
                    raise ValueError(
                        "Edge conflict is missing a2 edge."
                    )

                return Constraint.edge(
                    agent,
                    conflict.u2,
                    conflict.v2,
                    conflict.time,
                )

        raise ValueError(
            "Agent is not involved in the conflict."
        )

    # ========================================================
    # Correct joint-loop detection
    # ========================================================

    def detect_joint_loop(
        self,
        Pi: Dict[MetaAgent, JointPath],
        M: FrozenSet[MetaAgent],
        m_new: MetaAgent,
    ) -> FrozenSet[MetaAgent]:
        """
        Detect a repeated joint configuration involving m_new.

        A valid loop must include at least two meta-agents and must not consist
        solely of all participating meta-agents waiting at their goals.
        """
        self._check_deadline()

        final_time = self._max_final_time(Pi)

        if final_time <= 0:
            return frozenset()

        locations: Dict[
            MetaAgent,
            List[JointConfig],
        ] = {}

        operations = 0

        for meta_agent in M:
            locations[meta_agent] = []

            for time_step in range(
                final_time + 1
            ):
                operations += 1
                self._periodic_deadline_check(
                    operations
                )

                locations[meta_agent].append(
                    self._loc_meta(
                        Pi[meta_agent],
                        time_step,
                    )
                )

        move_prefix: Dict[
            MetaAgent,
            List[int],
        ] = {}

        for meta_agent in M:
            prefix = [0]

            for time_step in range(final_time):
                operations += 1
                self._periodic_deadline_check(
                    operations
                )

                moved = (
                    locations[meta_agent][time_step]
                    != locations[meta_agent][
                        time_step + 1
                    ]
                )

                prefix.append(
                    prefix[-1] + int(moved)
                )

            move_prefix[meta_agent] = prefix

        repeated_times: Dict[
            JointConfig,
            List[int],
        ] = {}

        for time_step, config in enumerate(
            locations[m_new]
        ):
            repeated_times.setdefault(
                config,
                [],
            ).append(time_step)

        for first_time in range(final_time):
            for second_time in repeated_times.get(
                locations[m_new][first_time],
                (),
            ):
                operations += 1
                self._periodic_deadline_check(
                    operations
                )

                if second_time <= first_time:
                    continue

                looping: Set[MetaAgent] = {
                    m_new
                }

                for meta_agent in M:
                    if meta_agent == m_new:
                        continue

                    if (
                        locations[meta_agent][first_time]
                        == locations[meta_agent][
                            second_time
                        ]
                    ):
                        looping.add(meta_agent)

                if len(looping) < 2:
                    continue

                terminal_wait = all(
                    locations[meta_agent][first_time]
                    == self._q_goal(meta_agent)
                    and move_prefix[meta_agent][second_time]
                    == move_prefix[meta_agent][first_time]
                    for meta_agent in looping
                )

                if not terminal_wait:
                    return frozenset(looping)

        return frozenset()

    # ========================================================
    # Conflict classification
    # ========================================================

    @staticmethod
    def _meta_of_agents(
        M: FrozenSet[MetaAgent],
    ) -> Dict[int, MetaAgent]:
        return {
            agent: meta_agent
            for meta_agent in M
            for agent in meta_agent
        }

    def _evaluate_conflict(
        self,
        node: _CTNode,
        conflict: Conflict,
        run_low_level,
    ) -> _ConflictEvaluation:
        self._check_deadline()

        meta_of = self._meta_of_agents(node.M)

        children = []
        increases = []

        for agent in (
            conflict.a1,
            conflict.a2,
        ):
            self._check_deadline()

            constraint = self.constraint_from_conflict(
                conflict,
                agent,
            )

            meta_agent = meta_of[agent]

            if constraint in node.C:
                children.append(
                    (
                        agent,
                        constraint,
                        meta_agent,
                        None,
                        "fail",
                    )
                )
                increases.append(True)
                continue

            child_constraints = (
                node.C
                | frozenset((constraint,))
            )

            (
                path,
                _expansions,
                status,
            ) = run_low_level(
                meta_agent,
                child_constraints,
                "conflict",
                node.Pi,
            )

            if status == "timeout":
                raise _SearchTimeout

            children.append(
                (
                    agent,
                    constraint,
                    meta_agent,
                    path,
                    status,
                )
            )

            if path is None:
                increases.append(True)
            else:
                increases.append(
                    self.path_cost(
                        meta_agent,
                        path,
                    )
                    > node.path_costs[
                        meta_agent
                    ]
                )

        if all(increases):
            rank = 0
        elif any(increases):
            rank = 1
        else:
            rank = 2

        return _ConflictEvaluation(
            conflict=conflict,
            rank=rank,
            children=tuple(children),
        )

    def _matching_lower_bound(
        self,
        edges: Iterable[
            Tuple[MetaAgent, MetaAgent]
        ],
    ) -> int:
        """
        Return the size of a deterministic greedy matching.

        Any matching of cardinal-conflict edges provides an admissible lower
        bound. It need not be a maximum matching. A smaller matching only
        weakens the heuristic.
        """
        normalized = []

        for first, second in edges:
            self._check_deadline()

            if first == second:
                continue

            first_key = tuple(sorted(first))
            second_key = tuple(sorted(second))

            if second_key < first_key:
                first, second = second, first
                first_key, second_key = (
                    second_key,
                    first_key,
                )

            normalized.append(
                (
                    first_key,
                    second_key,
                    first,
                    second,
                )
            )

        normalized.sort(
            key=lambda item: (
                item[0],
                item[1],
            )
        )

        matched: Set[MetaAgent] = set()
        matching_size = 0

        for (
            _first_key,
            _second_key,
            first,
            second,
        ) in normalized:
            self._check_deadline()

            if (
                first in matched
                or second in matched
            ):
                continue

            matched.add(first)
            matched.add(second)
            matching_size += 1

        return matching_size

    def _score_node(
        self,
        node: _CTNode,
        run_low_level,
    ) -> Tuple[
        Optional[_ConflictEvaluation],
        int,
        int,
        int,
    ]:
        self._check_deadline()

        if not node.conflicts:
            return None, 0, 0, 0

        if not self.use_cardinal_priority:
            evaluation = self._evaluate_conflict(
                node,
                node.conflicts[0],
                run_low_level,
            )

            return (
                evaluation,
                0,
                int(evaluation.rank == 0),
                1,
            )

        conflicts: Sequence[Conflict] = (
            node.conflicts
        )

        if (
            self.max_conflicts_to_classify
            is not None
        ):
            conflicts = conflicts[
                : self.max_conflicts_to_classify
            ]

        meta_of = self._meta_of_agents(node.M)

        selected: Optional[
            _ConflictEvaluation
        ] = None

        cardinal_edges: Set[
            Tuple[MetaAgent, MetaAgent]
        ] = set()

        cardinal_count = 0
        classifications = 0

        for conflict in conflicts:
            self._check_deadline()

            evaluation = self._evaluate_conflict(
                node,
                conflict,
                run_low_level,
            )

            classifications += 1

            evaluation_key = (
                evaluation.rank,
                conflict.time,
                conflict.a1,
                conflict.a2,
                (
                    0
                    if conflict.kind == "vertex"
                    else 1
                ),
            )

            if selected is None:
                selected = evaluation
            else:
                selected_conflict = (
                    selected.conflict
                )

                selected_key = (
                    selected.rank,
                    selected_conflict.time,
                    selected_conflict.a1,
                    selected_conflict.a2,
                    (
                        0
                        if selected_conflict.kind
                        == "vertex"
                        else 1
                    ),
                )

                if evaluation_key < selected_key:
                    selected = evaluation

            if evaluation.rank == 0:
                cardinal_count += 1

                first = meta_of[
                    conflict.a1
                ]
                second = meta_of[
                    conflict.a2
                ]

                if first != second:
                    if tuple(sorted(second)) < tuple(
                        sorted(first)
                    ):
                        first, second = (
                            second,
                            first,
                        )

                    cardinal_edges.add(
                        (first, second)
                    )

                if (
                    not self
                    .use_high_level_matching_heuristic
                ):
                    # A cardinal conflict is already the highest priority.
                    break

        heuristic = 0

        if self.use_high_level_matching_heuristic:
            heuristic = self._matching_lower_bound(
                cardinal_edges
            )

        return (
            selected,
            heuristic,
            cardinal_count,
            classifications,
        )

    # ========================================================
    # CT duplicate suppression
    # ========================================================

    @staticmethod
    def _node_signature(
        node: _CTNode,
    ) -> Tuple[
        Tuple[Tuple[int, ...], ...],
        FrozenSet[Constraint],
        Tuple[
            Tuple[
                Tuple[int, ...],
                Tuple[JointConfig, ...],
            ],
            ...,
        ],
    ]:
        partition = tuple(
            sorted(
                tuple(sorted(meta_agent))
                for meta_agent in node.M
            )
        )

        paths = tuple(
            sorted(
                (
                    tuple(sorted(meta_agent)),
                    tuple(node.Pi[meta_agent]),
                )
                for meta_agent in node.M
            )
        )

        return (
            partition,
            node.C,
            paths,
        )

    # ========================================================
    # Main search
    # ========================================================

    def solve(
        self,
        verbose: bool = False,
    ):
        deadline = (
            time.perf_counter()
            + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )

        self._active_deadline = deadline

        self._constraint_index_cache.clear()
        self._low_level_cache.clear()
        self._cat_low_level_cache.clear()

        ct_expansions = 0
        generated = 0
        merges = 0
        duplicate_nodes_pruned = 0

        merge_replan_successes = 0
        merge_replan_failures = 0
        merge_sizes: List[int] = []
        max_meta_agent_size = (
            1 if self.agents else 0
        )

        low_level_calls = 0
        low_level_expansions = 0
        low_level_time_sec = 0.0

        root_low_level_calls = 0
        root_low_level_expansions = 0
        root_low_level_time_sec = 0.0

        conflict_low_level_calls = 0
        conflict_low_level_expansions = 0
        conflict_low_level_time_sec = 0.0

        merge_low_level_calls = 0
        merge_low_level_expansions = 0
        merge_low_level_time_sec = 0.0

        cardinal_conflicts_selected = 0
        semi_cardinal_conflicts_selected = 0
        non_cardinal_conflicts_selected = 0
        conflict_classification_calls = 0
        bypasses = 0

        log: List[str] = []

        def run_low_level(
            meta_agent: MetaAgent,
            constraints: FrozenSet[Constraint],
            phase: str,
            Pi_context: Optional[
                Dict[MetaAgent, JointPath]
            ] = None,
        ) -> Tuple[
            Optional[JointPath],
            int,
            str,
        ]:
            nonlocal low_level_calls
            nonlocal low_level_expansions
            nonlocal low_level_time_sec

            nonlocal root_low_level_calls
            nonlocal root_low_level_expansions
            nonlocal root_low_level_time_sec

            nonlocal conflict_low_level_calls
            nonlocal conflict_low_level_expansions
            nonlocal conflict_low_level_time_sec

            nonlocal merge_low_level_calls
            nonlocal merge_low_level_expansions
            nonlocal merge_low_level_time_sec

            if self._deadline_passed(deadline):
                return None, 0, "timeout"

            started = time.perf_counter()

            try:
                (
                    path,
                    expansions,
                    status,
                ) = self._low_level_with_context(
                    meta_agent,
                    constraints,
                    Pi_context,
                )
            except _SearchTimeout:
                path = None
                expansions = 0
                status = "timeout"

            elapsed = (
                time.perf_counter() - started
            )

            if (
                status != "timeout"
                and self._deadline_passed(
                    deadline
                )
            ):
                path = None
                status = "timeout"

            low_level_calls += 1
            low_level_expansions += expansions
            low_level_time_sec += elapsed

            if phase == "root":
                root_low_level_calls += 1
                root_low_level_expansions += (
                    expansions
                )
                root_low_level_time_sec += (
                    elapsed
                )

            elif phase == "conflict":
                conflict_low_level_calls += 1
                conflict_low_level_expansions += (
                    expansions
                )
                conflict_low_level_time_sec += (
                    elapsed
                )

            elif phase == "merge":
                merge_low_level_calls += 1
                merge_low_level_expansions += (
                    expansions
                )
                merge_low_level_time_sec += (
                    elapsed
                )

            else:
                raise ValueError(
                    f"Unknown low-level phase: {phase}"
                )

            return path, expansions, status

        def make_info(
            status: str,
        ) -> Dict[str, object]:
            timeout_overrun = 0.0

            if (
                deadline is not None
                and time.perf_counter() > deadline
            ):
                timeout_overrun = (
                    time.perf_counter()
                    - deadline
                )

            return {
                "status": status,
                "ct_expansions": ct_expansions,
                "high_level_expansions": (
                    ct_expansions
                ),
                "generated": generated,
                "merges": merges,
                "duplicate_nodes_pruned": (
                    duplicate_nodes_pruned
                ),
                "merge_replan_successes": (
                    merge_replan_successes
                ),
                "merge_replan_failures": (
                    merge_replan_failures
                ),
                "merge_sizes": list(
                    merge_sizes
                ),
                "max_meta_agent_size": (
                    max_meta_agent_size
                ),
                "low_level_calls": (
                    low_level_calls
                ),
                "low_level_expansions": (
                    low_level_expansions
                ),
                "low_level_time_sec": (
                    low_level_time_sec
                ),
                "root_low_level_calls": (
                    root_low_level_calls
                ),
                "root_low_level_expansions": (
                    root_low_level_expansions
                ),
                "root_low_level_time_sec": (
                    root_low_level_time_sec
                ),
                "conflict_low_level_calls": (
                    conflict_low_level_calls
                ),
                "conflict_low_level_expansions": (
                    conflict_low_level_expansions
                ),
                "conflict_low_level_time_sec": (
                    conflict_low_level_time_sec
                ),
                "merge_low_level_calls": (
                    merge_low_level_calls
                ),
                "merge_low_level_expansions": (
                    merge_low_level_expansions
                ),
                "merge_low_level_time_sec": (
                    merge_low_level_time_sec
                ),
                "total_expansions": (
                    ct_expansions
                    + low_level_expansions
                ),
                "cardinal_conflicts_selected": (
                    cardinal_conflicts_selected
                ),
                "semi_cardinal_conflicts_selected": (
                    semi_cardinal_conflicts_selected
                ),
                "non_cardinal_conflicts_selected": (
                    non_cardinal_conflicts_selected
                ),
                "conflict_classification_calls": (
                    conflict_classification_calls
                ),
                "bypasses": bypasses,
                "high_level_heuristic": (
                    "greedy_cardinal_matching"
                    if self
                    .use_high_level_matching_heuristic
                    else "none"
                ),
                "high_level_order": (
                    "cost_plus_admissible_matching_lower_bound"
                    if self.use_high_level_matching_heuristic
                    else "node_cost"
                ),
                "merge_constraint_policy": "retain_accumulated_constraints",
                "max_conflicts_to_classify": (
                    self
                    .max_conflicts_to_classify
                ),
                "timeout_overrun_sec": (
                    timeout_overrun
                ),
                "optimal": status in {
                    "solution",
                    "no_solution",
                },
                "log": log,
            }

        try:
            root_M = frozenset(
                frozenset((agent,))
                for agent in self.agents
            )

            root_C: FrozenSet[
                Constraint
            ] = frozenset()

            root_Pi: Dict[
                MetaAgent,
                JointPath,
            ] = {}

            root_costs: Dict[
                MetaAgent,
                int,
            ] = {}

            for meta_agent in sorted(
                root_M,
                key=lambda item: tuple(
                    sorted(item)
                ),
            ):
                self._check_deadline()

                (
                    path,
                    _expansions,
                    status,
                ) = run_low_level(
                    meta_agent,
                    root_C,
                    "root",
                    root_Pi,
                )

                if status == "timeout":
                    return (
                        None,
                        make_info("timeout"),
                    )

                if path is None:
                    info = make_info("no_solution")
                    info["termination_reason"] = "root_low_level_infeasible"
                    return None, info

                root_Pi[meta_agent] = path
                root_costs[meta_agent] = (
                    self.path_cost(
                        meta_agent,
                        path,
                    )
                )

            root_conflicts = self.all_conflicts(
                root_Pi,
                root_M,
            )

            root = _CTNode(
                M=root_M,
                C=root_C,
                Pi=root_Pi,
                path_costs=root_costs,
                cost=sum(root_costs.values()),
                conflicts=root_conflicts,
            )

            (
                root.selected_evaluation,
                root.h_cardinal,
                root.cardinal_count,
                classifications,
            ) = self._score_node(
                root,
                run_low_level,
            )

            conflict_classification_calls += (
                classifications
            )

            OPEN = []
            counter = itertools.count()

            seen_signatures: Set[
                object
            ] = set()

            def push(
                node: _CTNode,
            ) -> bool:
                nonlocal duplicate_nodes_pruned

                signature = self._node_signature(
                    node
                )

                if signature in seen_signatures:
                    duplicate_nodes_pruned += 1
                    return False

                seen_signatures.add(signature)

                heapq.heappush(
                    OPEN,
                    (
                        node.cost
                        + node.h_cardinal,
                        node.cost,
                        -node.cardinal_count,
                        len(node.conflicts),
                        next(counter),
                        node,
                    ),
                )

                return True

            if push(root):
                generated = 1

            while OPEN:
                self._check_deadline()

                (
                    _lower_bound,
                    _cost,
                    _negative_cardinal_count,
                    _conflict_count,
                    _tie,
                    node,
                ) = heapq.heappop(OPEN)

                ct_expansions += 1

                if verbose:
                    log.append(
                        f"Pop CT node "
                        f"{ct_expansions}: "
                        f"cost={node.cost}, "
                        f"h={node.h_cardinal}, "
                        f"|C|={len(node.C)}, "
                        f"conflicts="
                        f"{len(node.conflicts)}, "
                        f"M="
                        f"{[sorted(m) for m in node.M]}"
                    )

                # --------------------------------------------
                # Loop-triggered merge
                # --------------------------------------------

                looping = frozenset()

                if node.m_new is not None:
                    looping = (
                        self.detect_joint_loop(
                            node.Pi,
                            node.M,
                            node.m_new,
                        )
                    )

                if looping:
                    merges += 1

                    merged = frozenset().union(*looping)
                    merge_sizes.append(len(merged))
                    max_meta_agent_size = max(max_meta_agent_size, len(merged))

                    new_M = frozenset(
                        (
                            node.M - looping
                        )
                        | {merged}
                    )

                    # CBS-Star intentionally retains all accumulated CT
                    # constraints. Constraint objects do not record the opposing
                    # agent, so internal-origin constraints cannot be removed
                    # selectively without changing the constraint representation.

                    new_Pi = dict(node.Pi)
                    new_costs = dict(
                        node.path_costs
                    )

                    removed_cost = 0

                    for old_meta_agent in looping:
                        removed_cost += (
                            new_costs.pop(
                                old_meta_agent
                            )
                        )
                        new_Pi.pop(
                            old_meta_agent,
                            None,
                        )

                    (
                        merged_path,
                        _expansions,
                        status,
                    ) = run_low_level(
                        merged,
                        node.C,
                        "merge",
                        node.Pi,
                    )

                    if status == "timeout":
                        return (
                            None,
                            make_info("timeout"),
                        )

                    if merged_path is None:
                        merge_replan_failures += 1

                        relevant = (
                            self
                            ._relevant_constraints(
                                merged,
                                node.C,
                            )
                        )

                        if not relevant:
                            return (
                                None,
                                make_info(
                                    "no_solution"
                                ),
                            )

                        (
                            unconstrained,
                            _expansions,
                            certificate_status,
                        ) = run_low_level(
                            merged,
                            frozenset(),
                            "merge",
                            node.Pi,
                        )

                        if (
                            certificate_status
                            == "timeout"
                        ):
                            return (
                                None,
                                make_info(
                                    "timeout"
                                ),
                            )

                        if unconstrained is None:
                            return (
                                None,
                                make_info(
                                    "no_solution"
                                ),
                            )

                        # The constrained branch is infeasible.
                        continue

                    merge_replan_successes += 1

                    new_Pi[merged] = (
                        merged_path
                    )

                    new_costs[merged] = (
                        self.path_cost(
                            merged,
                            merged_path,
                        )
                    )

                    conflicts = (
                        self
                        ._incremental_conflicts(
                            node.conflicts,
                            new_Pi,
                            new_M,
                            merged,
                        )
                    )

                    child = _CTNode(
                        M=new_M,
                        C=node.C,
                        Pi=new_Pi,
                        path_costs=new_costs,
                        cost=(
                            node.cost
                            - removed_cost
                            + new_costs[merged]
                        ),
                        conflicts=conflicts,
                        m_new=merged,
                    )

                    (
                        child.selected_evaluation,
                        child.h_cardinal,
                        child.cardinal_count,
                        classifications,
                    ) = self._score_node(
                        child,
                        run_low_level,
                    )

                    conflict_classification_calls += (
                        classifications
                    )

                    if push(child):
                        generated += 1

                    continue

                # --------------------------------------------
                # Goal
                # --------------------------------------------

                if not node.conflicts:
                    info = make_info(
                        "solution"
                    )
                    info["final_cost"] = (
                        node.cost
                    )

                    return node.Pi, info

                # --------------------------------------------
                # Conflict resolution
                # --------------------------------------------

                evaluation = (
                    node.selected_evaluation
                )

                if evaluation is None:
                    (
                        evaluation,
                        node.h_cardinal,
                        node.cardinal_count,
                        classifications,
                    ) = self._score_node(
                        node,
                        run_low_level,
                    )

                    conflict_classification_calls += (
                        classifications
                    )

                if evaluation is None:
                    info = make_info(
                        "solution"
                    )
                    info["final_cost"] = (
                        node.cost
                    )

                    return node.Pi, info

                if evaluation.rank == 0:
                    cardinal_conflicts_selected += 1
                elif evaluation.rank == 1:
                    semi_cardinal_conflicts_selected += 1
                else:
                    non_cardinal_conflicts_selected += 1

                child_candidates: List[
                    _CTNode
                ] = []

                for (
                    _agent,
                    constraint,
                    meta_agent,
                    path,
                    status,
                ) in evaluation.children:
                    self._check_deadline()

                    if status == "timeout":
                        return (
                            None,
                            make_info("timeout"),
                        )

                    if path is None:
                        continue

                    if constraint in node.C:
                        continue

                    child_C = (
                        node.C
                        | frozenset(
                            (constraint,)
                        )
                    )

                    child_Pi = dict(
                        node.Pi
                    )
                    child_Pi[meta_agent] = path

                    child_costs = dict(
                        node.path_costs
                    )

                    new_path_cost = (
                        self.path_cost(
                            meta_agent,
                            path,
                        )
                    )

                    child_costs[meta_agent] = (
                        new_path_cost
                    )

                    conflicts = (
                        self
                        ._incremental_conflicts(
                            node.conflicts,
                            child_Pi,
                            node.M,
                            meta_agent,
                        )
                    )

                    child = _CTNode(
                        M=node.M,
                        C=child_C,
                        Pi=child_Pi,
                        path_costs=child_costs,
                        cost=(
                            node.cost
                            - node.path_costs[
                                meta_agent
                            ]
                            + new_path_cost
                        ),
                        conflicts=conflicts,
                        m_new=meta_agent,
                    )

                    (
                        child.selected_evaluation,
                        child.h_cardinal,
                        child.cardinal_count,
                        classifications,
                    ) = self._score_node(
                        child,
                        run_low_level,
                    )

                    conflict_classification_calls += (
                        classifications
                    )

                    child_candidates.append(
                        child
                    )

                bypass_child: Optional[
                    _CTNode
                ] = None

                if (
                    self.use_bypass
                    and evaluation.rank == 2
                ):
                    eligible = [
                        child
                        for child
                        in child_candidates
                        if (
                            child.cost
                            == node.cost
                            and len(
                                child.conflicts
                            )
                            < len(
                                node.conflicts
                            )
                        )
                    ]

                    if eligible:
                        eligible.sort(
                            key=lambda child: (
                                len(
                                    child.conflicts
                                ),
                                -child.cardinal_count,
                                child.h_cardinal,
                            )
                        )

                        bypass_child = (
                            eligible[0]
                        )

                if bypass_child is not None:
                    bypasses += 1

                    if push(bypass_child):
                        generated += 1
                else:
                    for child in child_candidates:
                        if push(child):
                            generated += 1

            return (
                None,
                make_info("no_solution"),
            )

        except _SearchTimeout:
            return (
                None,
                make_info("timeout"),
            )

        finally:
            self._active_deadline = None


__all__ = [
    "CBSStar",
    "Conflict",
    "Constraint",
    "JointConfig",
    "JointPath",
    "MetaAgent",
    "Vertex",
]