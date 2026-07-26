from __future__ import annotations

"""
Enhanced, self-contained Conflict-Based Search.

Improvements over the basic CBS implementation:

* reports final_cost for successful solutions;
* low-level A* memoization;
* compiled per-agent constraint indexes;
* CAT tie-breaking without changing optimal path costs;
* complete conflict collection and incremental conflict updates;
* cardinal, semi-cardinal, and non-cardinal conflict classification;
* cardinal-conflict prioritization;
* admissible greedy matching lower bound for SOC;
* standard same-cost ICBS bypass;
* configurable conflict-classification limit;
* cached conflict evaluations in CT nodes;
* duplicate CT-node suppression;
* detailed statistics and reliable deadline checks.

This remains standard CBS: it does not perform Complete-CBS loop detection or
meta-agent merging.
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


Vertex = Hashable
Path = Tuple[Vertex, ...]


# ============================================================
# Public data types
# ============================================================

@dataclass(frozen=True)
class Constraint:
    kind: str
    agent: int
    time: int
    u: Vertex
    v: Optional[Vertex] = None

    @staticmethod
    def vertex(
        agent: int,
        vertex: Vertex,
        time_step: int,
    ) -> "Constraint":
        return Constraint(
            kind="vertex",
            agent=agent,
            time=time_step,
            u=vertex,
        )

    @staticmethod
    def edge(
        agent: int,
        source: Vertex,
        target: Vertex,
        time_step: int,
    ) -> "Constraint":
        return Constraint(
            kind="edge",
            agent=agent,
            time=time_step,
            u=source,
            v=target,
        )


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
# Internal data types
# ============================================================

class _SearchTimeout(Exception):
    """Internal exception used to abort deeply nested operations."""


@dataclass(frozen=True)
class _ConstraintIndex:
    latest_time: int
    vertex: Dict[int, FrozenSet[Vertex]]
    edge: Dict[int, FrozenSet[Tuple[Vertex, Vertex]]]


@dataclass(frozen=True)
class _CachedLowLevelResult:
    path: Optional[Path]
    status: str


@dataclass(frozen=True)
class _ConflictEvaluation:
    # 0 = cardinal, 1 = semi-cardinal, 2 = non-cardinal.
    conflict: Conflict
    rank: int

    # agent, new constraint, replanned path, low-level status
    children: Tuple[
        Tuple[
            int,
            Constraint,
            Optional[Path],
            str,
        ],
        ...,
    ]


@dataclass
class CTNode:
    constraints: FrozenSet[Constraint]
    paths: Dict[int, Path]
    path_costs: Dict[int, int]
    cost: int
    conflicts: Tuple[Conflict, ...]

    h_cardinal: int = 0
    cardinal_count: int = 0

    # Reused when the node is popped so classification is not repeated.
    selected_evaluation: Optional[_ConflictEvaluation] = None


# ============================================================
# CBS
# ============================================================

class CBS:
    """
    Optimal Conflict-Based Search.

    The matching heuristic is enabled only for the SOC objective. For makespan,
    conflict prioritization and bypass remain available, but the additional
    matching lower bound is disabled.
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
        if set(starts) != set(goals):
            raise ValueError(
                "starts and goals must contain the same agent IDs."
            )

        normalized_objective = objective.lower()

        if normalized_objective == "soc":
            self.objective = "SOC"
        elif normalized_objective == "makespan":
            self.objective = "makespan"
        else:
            raise ValueError(f"Unknown objective: {objective}")

        if max_runtime_sec is not None and max_runtime_sec <= 0:
            raise ValueError(
                "max_runtime_sec must be positive or None."
            )

        if (
            max_conflicts_to_classify is not None
            and max_conflicts_to_classify <= 0
        ):
            raise ValueError(
                "max_conflicts_to_classify must be positive or None."
            )

        if deadline_check_interval <= 0:
            raise ValueError(
                "deadline_check_interval must be positive."
            )

        self.graph: Dict[Vertex, List[Vertex]] = {
            vertex: list(dict.fromkeys(neighbors))
            for vertex, neighbors in graph.items()
        }

        self.starts = dict(starts)
        self.goals = dict(goals)
        self.agents = tuple(sorted(starts))
        self.max_runtime_sec = max_runtime_sec

        self.use_cat = use_cat
        self.use_cardinal_priority = use_cardinal_priority
        self.use_bypass = use_bypass

        # The cardinal matching lower bound implemented here is for SOC.
        self.use_high_level_matching_heuristic = (
            use_high_level_matching_heuristic
            and self.objective == "SOC"
        )

        self.max_conflicts_to_classify = (
            max_conflicts_to_classify
        )
        self.deadline_check_interval = deadline_check_interval

        self.vertices: Set[Vertex] = set(self.graph)

        for neighbors in self.graph.values():
            self.vertices.update(neighbors)

        for vertex in self.vertices:
            self.graph.setdefault(vertex, [])

        for agent in self.agents:
            if self.starts[agent] not in self.vertices:
                raise ValueError(
                    f"Start of agent {agent} is not in the graph."
                )

            if self.goals[agent] not in self.vertices:
                raise ValueError(
                    f"Goal of agent {agent} is not in the graph."
                )

        if len(set(self.starts.values())) != len(self.starts):
            raise ValueError("Agent starts must be distinct.")

        if len(set(self.goals.values())) != len(self.goals):
            raise ValueError("Agent goals must be distinct.")

        self.reverse_graph = self._build_reverse_graph()

        self.dist_to_goal: Dict[int, Dict[Vertex, int]] = {
            agent: self._compute_distances_to_goal(
                self.goals[agent]
            )
            for agent in self.agents
        }

        self._constraint_index_cache: Dict[
            Tuple[int, FrozenSet[Constraint]],
            _ConstraintIndex,
        ] = {}

        self._low_level_cache: Dict[
            Tuple[int, FrozenSet[Constraint]],
            _CachedLowLevelResult,
        ] = {}

        self._cat_low_level_cache: Dict[
            Tuple[
                int,
                FrozenSet[Constraint],
                Tuple[
                    Tuple[int, Tuple[Vertex, ...]],
                    ...,
                ],
            ],
            _CachedLowLevelResult,
        ] = {}

        self._active_deadline: Optional[float] = None

    # ========================================================
    # Deadline handling
    # ========================================================

    @staticmethod
    def timed_out(
        deadline: Optional[float],
    ) -> bool:
        return (
            deadline is not None
            and time.perf_counter() >= deadline
        )

    def _check_deadline(self) -> None:
        if self.timed_out(self._active_deadline):
            raise _SearchTimeout

    def _periodic_deadline_check(
        self,
        operation_count: int,
    ) -> None:
        if (
            operation_count
            % self.deadline_check_interval
            == 0
        ):
            self._check_deadline()

    # ========================================================
    # Graph preprocessing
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

        while queue:
            vertex = queue.popleft()

            for predecessor in self.reverse_graph.get(
                vertex,
                (),
            ):
                if predecessor in distances:
                    continue

                distances[predecessor] = (
                    distances[vertex] + 1
                )
                queue.append(predecessor)

        return distances

    def heuristic(
        self,
        agent: int,
        vertex: Vertex,
    ) -> int:
        return self.dist_to_goal[agent].get(
            vertex,
            10**12,
        )

    # ========================================================
    # Path costs
    # ========================================================

    @staticmethod
    def path_cost(path: Path) -> int:
        return len(path) - 1

    def solution_cost(
        self,
        paths: Dict[int, Path],
    ) -> int:
        if not paths:
            return 0

        if self.objective == "SOC":
            return sum(
                self.path_cost(path)
                for path in paths.values()
            )

        return max(
            self.path_cost(path)
            for path in paths.values()
        )

    def _cost_from_path_costs(
        self,
        path_costs: Dict[int, int],
    ) -> int:
        if not path_costs:
            return 0

        if self.objective == "SOC":
            return sum(path_costs.values())

        return max(path_costs.values())

    @staticmethod
    def loc(
        path: Path,
        time_step: int,
    ) -> Vertex:
        if time_step < len(path):
            return path[time_step]

        return path[-1]

    # ========================================================
    # Constraint indexing
    # ========================================================

    @staticmethod
    def _relevant_constraints(
        agent: int,
        constraints: FrozenSet[Constraint],
    ) -> FrozenSet[Constraint]:
        return frozenset(
            constraint
            for constraint in constraints
            if constraint.agent == agent
        )

    def _compile_constraints(
        self,
        agent: int,
        constraints: FrozenSet[Constraint],
    ) -> _ConstraintIndex:
        relevant = self._relevant_constraints(
            agent,
            constraints,
        )

        key = (agent, relevant)
        cached = self._constraint_index_cache.get(key)

        if cached is not None:
            return cached

        vertex_constraints: Dict[
            int,
            Set[Vertex],
        ] = {}

        edge_constraints: Dict[
            int,
            Set[Tuple[Vertex, Vertex]],
        ] = {}

        latest_time = -1

        for constraint in relevant:
            self._check_deadline()

            latest_time = max(
                latest_time,
                constraint.time,
            )

            if constraint.kind == "vertex":
                vertex_constraints.setdefault(
                    constraint.time,
                    set(),
                ).add(constraint.u)

            elif constraint.kind == "edge":
                if constraint.v is None:
                    raise ValueError(
                        "Edge constraint is missing its target."
                    )

                edge_constraints.setdefault(
                    constraint.time,
                    set(),
                ).add(
                    (constraint.u, constraint.v)
                )

            else:
                raise ValueError(
                    f"Unknown constraint kind: {constraint.kind}"
                )

        result = _ConstraintIndex(
            latest_time=latest_time,
            vertex={
                time_step: frozenset(vertices)
                for time_step, vertices
                in vertex_constraints.items()
            },
            edge={
                time_step: frozenset(edges)
                for time_step, edges
                in edge_constraints.items()
            },
        )

        self._constraint_index_cache[key] = result
        return result

    @staticmethod
    def _safe_terminal(
        vertex: Vertex,
        time_step: int,
        index: _ConstraintIndex,
    ) -> bool:
        for constrained_time, vertices in index.vertex.items():
            if (
                constrained_time >= time_step
                and vertex in vertices
            ):
                return False

        # Usually CBS does not create wait-edge constraints, but supporting
        # them here makes the low-level solver robust.
        for constrained_time, edges in index.edge.items():
            if (
                constrained_time >= time_step
                and (vertex, vertex) in edges
            ):
                return False

        return True

    # ========================================================
    # CAT tie-breaking
    # ========================================================

    def _cat_signature(
        self,
        paths: Dict[int, Path],
        excluded_agent: int,
    ) -> Tuple[
        Tuple[int, Tuple[Vertex, ...]],
        ...,
    ]:
        return tuple(
            (
                agent,
                tuple(paths[agent]),
            )
            for agent in self.agents
            if (
                agent != excluded_agent
                and agent in paths
            )
        )

    def _cat_penalty(
        self,
        cat_paths: Dict[int, Path],
        source: Vertex,
        target: Vertex,
        time_step: int,
    ) -> int:
        penalty = 0
        operations = 0

        for path in cat_paths.values():
            operations += 1
            self._periodic_deadline_check(operations)

            other_now = self.loc(path, time_step)
            other_next = self.loc(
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

    # ========================================================
    # Low-level A*
    # ========================================================

    @staticmethod
    def _reconstruct_path(
        parent: Dict[
            Tuple[Vertex, int],
            Optional[Tuple[Vertex, int]],
        ],
        state: Tuple[Vertex, int],
    ) -> Path:
        path: List[Vertex] = []
        current: Optional[
            Tuple[Vertex, int]
        ] = state

        while current is not None:
            path.append(current[0])
            current = parent[current]

        path.reverse()
        return tuple(path)

    def _shortest_suffix(
        self,
        agent: int,
        start: Vertex,
        start_time: int,
        cat_paths: Dict[int, Path],
    ) -> Optional[Path]:
        distances = self.dist_to_goal[agent]

        if start not in distances:
            return None

        goal = self.goals[agent]
        current = start
        current_time = start_time

        suffix = [current]

        while current != goal:
            self._check_deadline()

            distance = distances[current]

            candidates = [
                neighbor
                for neighbor in self.graph[current]
                if distances.get(neighbor)
                == distance - 1
            ]

            if not candidates:
                return None

            candidates.sort(
                key=lambda target: (
                    self._cat_penalty(
                        cat_paths,
                        current,
                        target,
                        current_time,
                    ),
                    repr(target),
                )
            )

            current = candidates[0]
            current_time += 1
            suffix.append(current)

        return tuple(suffix)

    def _run_single_agent_astar(
        self,
        agent: int,
        constraints: FrozenSet[Constraint],
        cat_paths: Dict[int, Path],
    ) -> Tuple[
        Optional[Path],
        int,
        str,
    ]:
        start = self.starts[agent]
        goal = self.goals[agent]

        index = self._compile_constraints(
            agent,
            constraints,
        )

        if start in index.vertex.get(
            0,
            frozenset(),
        ):
            return None, 0, "fail"

        h_start = self.heuristic(agent, start)

        if h_start >= 10**12:
            return None, 0, "fail"

        counter = itertools.count()

        # f, accumulated CAT conflicts, h, -g, tie, vertex, time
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

        # (vertex, time) -> (g, CAT cost)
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
                        vertex,
                        time_step,
                        index,
                    )
                ):
                    return (
                        self._reconstruct_path(
                            parent,
                            state,
                        ),
                        expansions,
                        "success",
                    )

                # Once every temporal constraint has expired, an optimal
                # shortest-path suffix can be appended directly.
                if time_step > index.latest_time:
                    suffix = self._shortest_suffix(
                        agent,
                        vertex,
                        time_step,
                        cat_paths,
                    )

                    if suffix is None:
                        return None, expansions, "fail"

                    prefix = self._reconstruct_path(
                        parent,
                        state,
                    )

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
                        self.heuristic(
                            agent,
                            target,
                        ),
                        target == vertex,
                        repr(target),
                    )
                )

                for target in choices:
                    self._check_deadline()

                    if target in index.vertex.get(
                        time_step + 1,
                        frozenset(),
                    ):
                        continue

                    if (vertex, target) in index.edge.get(
                        time_step,
                        frozenset(),
                    ):
                        continue

                    h = self.heuristic(
                        agent,
                        target,
                    )

                    if h >= 10**12:
                        continue

                    next_time = time_step + 1
                    next_g = g + 1

                    next_cat_cost = (
                        cat_cost
                        + self._cat_penalty(
                            cat_paths,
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
                        <= (next_g, next_cat_cost)
                    ):
                        continue

                    best[next_state] = (
                        next_g,
                        next_cat_cost,
                    )
                    parent[next_state] = state

                    heapq.heappush(
                        OPEN,
                        (
                            next_g + h,
                            next_cat_cost,
                            h,
                            -next_g,
                            next(counter),
                            target,
                            next_time,
                        ),
                    )

        except _SearchTimeout:
            return None, expansions, "timeout"

        return None, expansions, "fail"

    def _low_level_with_context(
        self,
        agent: int,
        constraints: FrozenSet[Constraint],
        paths_context: Optional[
            Dict[int, Path]
        ],
    ) -> Tuple[
        Optional[Path],
        int,
        str,
    ]:
        relevant = self._relevant_constraints(
            agent,
            constraints,
        )

        if self.use_cat and paths_context is not None:
            signature = self._cat_signature(
                paths_context,
                agent,
            )

            cache_key = (
                agent,
                relevant,
                signature,
            )

            cached = self._cat_low_level_cache.get(
                cache_key
            )

            if cached is not None:
                return (
                    cached.path,
                    0,
                    cached.status,
                )

            cat_paths = {
                other_agent: path
                for other_agent, path
                in paths_context.items()
                if other_agent != agent
            }

            path, expansions, status = (
                self._run_single_agent_astar(
                    agent,
                    relevant,
                    cat_paths,
                )
            )

            if status != "timeout":
                self._cat_low_level_cache[
                    cache_key
                ] = _CachedLowLevelResult(
                    path=path,
                    status=status,
                )

            return path, expansions, status

        cache_key = (agent, relevant)
        cached = self._low_level_cache.get(cache_key)

        if cached is not None:
            return cached.path, 0, cached.status

        path, expansions, status = (
            self._run_single_agent_astar(
                agent,
                relevant,
                {},
            )
        )

        if status != "timeout":
            self._low_level_cache[
                cache_key
            ] = _CachedLowLevelResult(
                path=path,
                status=status,
            )

        return path, expansions, status

    def low_level_search(
        self,
        agent: int,
        constraints: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[
        Optional[Path],
        int,
        str,
    ]:
        previous_deadline = self._active_deadline

        if deadline is not None:
            self._active_deadline = deadline

        try:
            return self._low_level_with_context(
                agent,
                constraints,
                None,
            )
        finally:
            self._active_deadline = previous_deadline

    # ========================================================
    # Conflict detection
    # ========================================================

    def all_conflicts(
        self,
        paths: Dict[int, Path],
    ) -> Tuple[Conflict, ...]:
        final_time = max(
            (
                len(path) - 1
                for path in paths.values()
            ),
            default=0,
        )

        conflicts: List[Conflict] = []
        operations = 0

        for time_step in range(final_time + 1):
            occupied: Dict[
                Vertex,
                List[int],
            ] = {}

            for agent in self.agents:
                operations += 1
                self._periodic_deadline_check(
                    operations
                )

                vertex = self.loc(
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
                source = self.loc(
                    paths[agent],
                    time_step,
                )
                target = self.loc(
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
        paths: Dict[int, Path],
        changed_agent: int,
    ) -> Tuple[Conflict, ...]:
        kept = [
            conflict
            for conflict in parent_conflicts
            if (
                conflict.a1 != changed_agent
                and conflict.a2 != changed_agent
            )
        ]

        outside_agents = [
            agent
            for agent in self.agents
            if agent != changed_agent
        ]

        final_time = max(
            (
                len(path) - 1
                for path in paths.values()
            ),
            default=0,
        )

        added: List[Conflict] = []
        operations = 0

        for time_step in range(final_time + 1):
            changed_position = self.loc(
                paths[changed_agent],
                time_step,
            )

            for outside_agent in outside_agents:
                operations += 1
                self._periodic_deadline_check(
                    operations
                )

                outside_position = self.loc(
                    paths[outside_agent],
                    time_step,
                )

                if changed_position == outside_position:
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
                            vertex=changed_position,
                        )
                    )

            if time_step == final_time:
                continue

            changed_source = self.loc(
                paths[changed_agent],
                time_step,
            )
            changed_target = self.loc(
                paths[changed_agent],
                time_step + 1,
            )

            if changed_source == changed_target:
                continue

            for outside_agent in outside_agents:
                outside_source = self.loc(
                    paths[outside_agent],
                    time_step,
                )
                outside_target = self.loc(
                    paths[outside_agent],
                    time_step + 1,
                )

                if outside_source == outside_target:
                    continue

                if (
                    changed_source == outside_target
                    and changed_target == outside_source
                ):
                    a1, a2 = sorted(
                        (
                            changed_agent,
                            outside_agent,
                        )
                    )

                    if a1 == changed_agent:
                        u1, v1 = (
                            changed_source,
                            changed_target,
                        )
                        u2, v2 = (
                            outside_source,
                            outside_target,
                        )
                    else:
                        u1, v1 = (
                            outside_source,
                            outside_target,
                        )
                        u2, v2 = (
                            changed_source,
                            changed_target,
                        )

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
                        "Edge conflict is missing the first edge."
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
                        "Edge conflict is missing the second edge."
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
    # Cardinal-conflict classification
    # ========================================================

    def _evaluate_conflict(
        self,
        node: CTNode,
        conflict: Conflict,
        run_low_level,
    ) -> _ConflictEvaluation:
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

            if constraint in node.constraints:
                children.append(
                    (
                        agent,
                        constraint,
                        None,
                        "fail",
                    )
                )
                increases.append(True)
                continue

            child_constraints = (
                node.constraints
                | frozenset((constraint,))
            )

            path, _expansions, status = run_low_level(
                agent,
                child_constraints,
                "conflict",
                node.paths,
            )

            if status == "timeout":
                raise _SearchTimeout

            children.append(
                (
                    agent,
                    constraint,
                    path,
                    status,
                )
            )

            if path is None:
                increases.append(True)
                continue

            child_path_costs = dict(
                node.path_costs
            )
            child_path_costs[agent] = (
                self.path_cost(path)
            )

            child_cost = (
                self._cost_from_path_costs(
                    child_path_costs
                )
            )

            increases.append(
                child_cost > node.cost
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
        edges: Iterable[Tuple[int, int]],
    ) -> int:
        normalized = sorted(
            {
                tuple(sorted(edge))
                for edge in edges
                if edge[0] != edge[1]
            }
        )

        matched: Set[int] = set()
        matching_size = 0

        for first, second in normalized:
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
        node: CTNode,
        run_low_level,
    ) -> Tuple[
        Optional[_ConflictEvaluation],
        int,
        int,
        int,
    ]:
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

        selected: Optional[
            _ConflictEvaluation
        ] = None

        cardinal_edges: Set[
            Tuple[int, int]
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

                cardinal_edges.add(
                    tuple(
                        sorted(
                            (
                                conflict.a1,
                                conflict.a2,
                            )
                        )
                    )
                )

                if (
                    not self
                    .use_high_level_matching_heuristic
                ):
                    # Cardinal is already the highest possible priority.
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
    # Duplicate suppression
    # ========================================================

    def _node_signature(
        self,
        node: CTNode,
    ) -> Tuple[
        FrozenSet[Constraint],
        Tuple[Tuple[int, Path], ...],
    ]:
        self._check_deadline()

        return (
            node.constraints,
            tuple(
                (
                    agent,
                    node.paths[agent],
                )
                for agent in self.agents
            ),
        )

    # ========================================================
    # Main CBS search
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
        duplicate_nodes_pruned = 0

        low_level_calls = 0
        low_level_expansions = 0
        low_level_time_sec = 0.0

        root_low_level_calls = 0
        root_low_level_expansions = 0
        root_low_level_time_sec = 0.0

        conflict_low_level_calls = 0
        conflict_low_level_expansions = 0
        conflict_low_level_time_sec = 0.0

        cardinal_conflicts_selected = 0
        semi_cardinal_conflicts_selected = 0
        non_cardinal_conflicts_selected = 0
        conflict_classification_calls = 0
        bypasses = 0

        log: List[str] = []

        def run_low_level(
            agent: int,
            constraints: FrozenSet[Constraint],
            phase: str,
            paths_context: Optional[
                Dict[int, Path]
            ] = None,
        ) -> Tuple[
            Optional[Path],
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

            if self.timed_out(deadline):
                return None, 0, "timeout"

            started = time.perf_counter()

            try:
                path, expansions, status = (
                    self._low_level_with_context(
                        agent,
                        constraints,
                        paths_context,
                    )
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
                and self.timed_out(deadline)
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
                root_low_level_time_sec += elapsed

            elif phase == "conflict":
                conflict_low_level_calls += 1
                conflict_low_level_expansions += (
                    expansions
                )
                conflict_low_level_time_sec += elapsed

            else:
                raise ValueError(
                    f"Unknown low-level phase: {phase}"
                )

            return path, expansions, status

        def make_info(
            status: str,
            final_cost: Optional[int] = None,
        ) -> Dict[str, object]:
            timeout_overrun = 0.0

            if (
                deadline is not None
                and time.perf_counter() > deadline
            ):
                timeout_overrun = (
                    time.perf_counter() - deadline
                )

            return {
                "status": status,
                "ct_expansions": ct_expansions,
                "high_level_expansions": (
                    ct_expansions
                ),
                "generated": generated,
                "duplicate_nodes_pruned": (
                    duplicate_nodes_pruned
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
                "max_conflicts_to_classify": (
                    self
                    .max_conflicts_to_classify
                ),
                "timeout_overrun_sec": (
                    timeout_overrun
                ),
                "merges": 0,
                "max_meta_agent_size": 1,
                "final_cost": final_cost,
                "optimal": status in {
                    "solution",
                    "no_solution",
                    "no_solution_at_root",
                },
                "log": log,
            }

        try:
            root_constraints: FrozenSet[
                Constraint
            ] = frozenset()

            root_paths: Dict[int, Path] = {}
            root_path_costs: Dict[int, int] = {}

            # Plan root paths in deterministic agent order. CAT only affects
            # tie-breaking among equal-cost paths.
            for agent in self.agents:
                self._check_deadline()

                path, _expansions, status = run_low_level(
                    agent,
                    root_constraints,
                    "root",
                    root_paths,
                )

                if status == "timeout":
                    return None, make_info("timeout")

                if path is None:
                    return (
                        None,
                        make_info(
                            "no_solution_at_root"
                        ),
                    )

                root_paths[agent] = path
                root_path_costs[agent] = (
                    self.path_cost(path)
                )

            root = CTNode(
                constraints=root_constraints,
                paths=root_paths,
                path_costs=root_path_costs,
                cost=self._cost_from_path_costs(
                    root_path_costs
                ),
                conflicts=self.all_conflicts(
                    root_paths
                ),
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

            def push(node: CTNode) -> bool:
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
                    _negative_cardinals,
                    _number_conflicts,
                    _tie,
                    node,
                ) = heapq.heappop(OPEN)

                ct_expansions += 1

                if verbose:
                    log.append(
                        f"Expand CT node "
                        f"{ct_expansions}: "
                        f"cost={node.cost}, "
                        f"h={node.h_cardinal}, "
                        f"constraints="
                        f"{len(node.constraints)}, "
                        f"conflicts="
                        f"{len(node.conflicts)}"
                    )

                if not node.conflicts:
                    return (
                        node.paths,
                        make_info(
                            "solution",
                            final_cost=node.cost,
                        ),
                    )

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
                    return (
                        node.paths,
                        make_info(
                            "solution",
                            final_cost=node.cost,
                        ),
                    )

                if evaluation.rank == 0:
                    cardinal_conflicts_selected += 1
                elif evaluation.rank == 1:
                    semi_cardinal_conflicts_selected += 1
                else:
                    non_cardinal_conflicts_selected += 1

                child_candidates: List[
                    CTNode
                ] = []

                for (
                    agent,
                    new_constraint,
                    new_path,
                    low_level_status,
                ) in evaluation.children:
                    self._check_deadline()

                    if low_level_status == "timeout":
                        return (
                            None,
                            make_info("timeout"),
                        )

                    if new_path is None:
                        continue

                    if (
                        new_constraint
                        in node.constraints
                    ):
                        continue

                    new_constraints = (
                        node.constraints
                        | frozenset(
                            (new_constraint,)
                        )
                    )

                    new_paths = dict(node.paths)
                    new_paths[agent] = new_path

                    new_path_costs = dict(
                        node.path_costs
                    )
                    new_path_costs[agent] = (
                        self.path_cost(new_path)
                    )

                    child = CTNode(
                        constraints=new_constraints,
                        paths=new_paths,
                        path_costs=new_path_costs,
                        cost=self._cost_from_path_costs(
                            new_path_costs
                        ),
                        conflicts=(
                            self._incremental_conflicts(
                                node.conflicts,
                                new_paths,
                                agent,
                            )
                        ),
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

                    child_candidates.append(child)

                # Standard ICBS bypass:
                # for a non-cardinal conflict, retain only a same-cost child
                # that strictly reduces the number of conflicts.
                bypass_child: Optional[
                    CTNode
                ] = None

                if (
                    self.use_bypass
                    and evaluation.rank == 2
                ):
                    eligible = [
                        child
                        for child in child_candidates
                        if (
                            child.cost == node.cost
                            and len(child.conflicts)
                            < len(node.conflicts)
                        )
                    ]

                    if eligible:
                        eligible.sort(
                            key=lambda child: (
                                len(child.conflicts),
                                -child.cardinal_count,
                                child.h_cardinal,
                            )
                        )

                        bypass_child = eligible[0]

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
    "CBS",
    "Conflict",
    "Constraint",
    "CTNode",
    "Path",
    "Vertex",
]