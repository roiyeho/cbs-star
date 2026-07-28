from __future__ import annotations

"""Python port of the MAPF EPEA* implementation in ronistern/mapf.

The structure follows the original C# classes ``AStarWithPartialExpansion``
and ``WorldStateForPartialExpansion``:

* every standard state stores a target delta-f;
* an operator-selection function (OSF) computes each agent's legal
  single-agent operators and their individual delta-f values;
* dynamic programming identifies achievable suffix delta-f sums;
* only collision-free joint operators whose individual deltas sum to the
  current target are generated;
* after exhausting one target delta-f, the parent is reinserted into OPEN at
  the next achievable stored F value.

The public interface matches the other solvers in this project::

    solver = EPEAStar(graph, starts, goals, objective="SOC", max_runtime_sec=30)
    solution, info = solver.solve()

The returned solution has the shape::

    {frozenset(all_agent_ids): [joint_config_0, joint_config_1, ...]}

This port uses the permanent-arrival interpretation of sum of costs.  A
finished-agent mask makes this objective explicit and finite: an unfinished
agent may visit or leave its goal, while a finished agent must remain there.
"""

from collections import deque
from dataclasses import dataclass, field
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
MetaAgent = FrozenSet[int]
JointConfig = Tuple[Vertex, ...]
JointPath = List[JointConfig]
Solution = Dict[MetaAgent, JointPath]
StateKey = Tuple[JointConfig, int]

_INF = 10**18
_UNREACHABLE = 10**12


class _SearchTimeout(RuntimeError):
    """Internal exception used to abort deeply nested OSF generation."""


@dataclass(frozen=True, slots=True)
class _Operator:
    """One single-agent operator considered by the EPEA* OSF."""

    target: Vertex
    next_finished: bool
    step_cost: int
    delta_f: int


@dataclass(slots=True)
class _Record:
    config: JointConfig
    finished_mask: int
    g: int
    h: int
    parent: Optional[StateKey]

    # EPEA* partial-expansion data. These correspond to the C# fields
    # alreadyExpanded, targetDeltaF, singleAgentDeltaFs and fLookup.
    already_expanded: bool = False
    target_delta_f: int = 0
    operators: Optional[Tuple[Tuple[_Operator, ...], ...]] = None
    suffix_possible: Optional[Tuple[FrozenSet[int], ...]] = None
    achievable_delta_fs: Tuple[int, ...] = tuple()

    version: int = 0
    expansion_count: int = 0

    @property
    def key(self) -> StateKey:
        return self.config, self.finished_mask

    @property
    def static_f(self) -> int:
        return self.g + self.h

    @property
    def stored_f(self) -> int:
        return self.g + self.h + self.target_delta_f

    def clear_expansion_data(self) -> None:
        """Reset partial-expansion data when a record is reopened."""
        self.already_expanded = False
        self.target_delta_f = 0
        self.operators = None
        self.suffix_possible = None
        self.achievable_delta_fs = tuple()


class EPEAStar:
    """Optimal EPEA* solver for finite unweighted MAPF graphs.

    This is a close Python translation of the original MAPF EPEA* search
    structure from Roni Stern's public C# repository.  It uses the sum of
    individual shortest-path distances (SIC) heuristic and a MAPF-specific
    operator-selection function.

    Parameters
    ----------
    graph:
        Directed or undirected adjacency list. Waiting is added automatically.
    starts, goals:
        Maps from integer agent IDs to vertices. They must have identical keys.
    objective:
        ``"SOC"`` and common sum-of-cost aliases are accepted.  The original
        MAPF EPEA* code is an SOC solver; makespan is intentionally rejected.
    max_runtime_sec:
        Optional wall-clock limit shared by OPEN processing, OSF construction,
        dynamic programming, successor generation, and path reconstruction.
    deadline_check_interval:
        Check the shared deadline after this many small inner-loop operations.
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "SOC",
        max_runtime_sec: Optional[float] = None,
        *,
        deadline_check_interval: int = 128,
    ) -> None:
        self.objective = self._normalize_objective(objective)
        if self.objective != "soc":
            raise ValueError("This EPEAStar port supports only sum of costs (SOC).")

        if max_runtime_sec is not None and max_runtime_sec <= 0:
            raise ValueError("max_runtime_sec must be positive or None")
        if deadline_check_interval <= 0:
            raise ValueError("deadline_check_interval must be positive")
        if set(starts) != set(goals):
            raise ValueError("starts and goals must contain exactly the same agent IDs")

        self.starts = dict(starts)
        self.goals = dict(goals)
        self.agents: Tuple[int, ...] = tuple(sorted(self.starts))
        self.num_agents = len(self.agents)
        self.max_runtime_sec = max_runtime_sec
        self.deadline_check_interval = deadline_check_interval

        if len(set(self.starts.values())) != self.num_agents:
            raise ValueError("Agent starts must be distinct")
        if len(set(self.goals.values())) != self.num_agents:
            raise ValueError("Agent goals must be distinct")

        vertices: Set[Vertex] = set(graph)
        for neighbors in graph.values():
            vertices.update(neighbors)
        vertices.update(self.starts.values())
        vertices.update(self.goals.values())

        self.graph: Dict[Vertex, List[Vertex]] = {}
        for vertex in vertices:
            seen: Set[Vertex] = set()
            normalized: List[Vertex] = []
            for neighbor in graph.get(vertex, []):
                if neighbor == vertex or neighbor in seen:
                    continue
                seen.add(neighbor)
                normalized.append(neighbor)
            self.graph[vertex] = normalized

        self.start_config: JointConfig = tuple(self.starts[a] for a in self.agents)
        self.goal_config: JointConfig = tuple(self.goals[a] for a in self.agents)
        self.all_finished_mask = (1 << self.num_agents) - 1

        self.reverse_graph = self._build_reverse_graph()
        self.dist_to_goal: Tuple[Dict[Vertex, int], ...] = tuple(
            self._compute_distances_to_goal(self.goal_config[i])
            for i in range(self.num_agents)
        )

        # Stable move order: wait first in the raw order, then graph neighbors.
        self.moves: Dict[Vertex, Tuple[Vertex, ...]] = {
            vertex: tuple(dict.fromkeys((vertex, *self.graph[vertex])))
            for vertex in self.graph
        }

        self._deadline: Optional[float] = None
        self._inner_operations = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def solve(self, verbose: bool = False) -> Tuple[Optional[Solution], Dict[str, object]]:
        started = time.perf_counter()
        self._deadline = (
            started + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )
        self._inner_operations = 0

        stats: Dict[str, object] = {
            "status": "running",
            "algorithm": "epea_star_stern_port",
            "objective": "SOC",
            "soc_semantics": "permanent_arrival",
            "optimal": False,
            "timed_out": False,
            "elapsed_sec": 0.0,
            "timeout_overrun_sec": 0.0,
            "final_cost": None,
            # Existing benchmark-compatible EPEA* counters.
            "partial_expansions": 0,
            "full_expansions": 0,
            "operator_selection_calls": 0,
            "operator_nodes_expanded": 0,
            "complete_joint_assignments": 0,
            "collision_prunes": 0,
            "successors_generated": 0,
            "duplicate_successors": 0,
            "generated": 0,
            "explored": 0,
            "reopened": 0,
            "max_open_size": 0,
            # Additional source-oriented and diagnostic counters.
            "generated_standard_states": 0,
            "open_pushes": 0,
            "stale_open_entries": 0,
            "closed_list_hits": 0,
            "parent_reinsertions": 0,
            "target_delta_advances": 0,
            "osf_suffix_prunes": 0,
            "individual_operators_considered": 0,
            "individual_operators_legal": 0,
            "max_target_delta_f": 0,
            "max_open_f": 0,
            "solution_depth": None,
            "individual_costs": None,
            "log": [],
        }
        log: List[str] = stats["log"]  # type: ignore[assignment]

        try:
            if self.num_agents == 0:
                stats.update(
                    status="solution",
                    optimal=True,
                    final_cost=0,
                    generated=1,
                    explored=1,
                    generated_standard_states=1,
                    solution_depth=0,
                    individual_costs=[],
                )
                return {}, self._finish_stats(stats, started)

            if any(
                self.start_config[i] not in self.dist_to_goal[i]
                for i in range(self.num_agents)
            ):
                stats.update(status="no_solution", optimal=True)
                return None, self._finish_stats(stats, started)

            root_h = self._heuristic(self.start_config, 0)
            root = _Record(
                config=self.start_config,
                finished_mask=0,
                g=0,
                h=root_h,
                parent=None,
            )

            records: Dict[StateKey, _Record] = {root.key: root}
            counter = itertools.count()
            open_heap: List[Tuple[int, int, int, int, int, StateKey, int]] = []

            def push(record: _Record, *, is_reopen: bool = False) -> None:
                record.version += 1
                is_goal = int(self._goal_test(record))
                # Original code prefers goal nodes and then larger g on f ties.
                heapq.heappush(
                    open_heap,
                    (
                        record.stored_f,
                        -is_goal,
                        -record.g,
                        -record.target_delta_f,
                        next(counter),
                        record.key,
                        record.version,
                    ),
                )
                stats["open_pushes"] = int(stats["open_pushes"]) + 1
                stats["max_open_size"] = max(
                    int(stats["max_open_size"]), len(open_heap)
                )
                stats["max_open_f"] = max(
                    int(stats["max_open_f"]), record.stored_f
                )
                if is_reopen:
                    stats["reopened"] = int(stats["reopened"]) + 1

            push(root)
            stats["generated_standard_states"] = 1
            stats["generated"] = 1
            stats["explored"] = 1

            while open_heap:
                self._check_deadline()
                (
                    stored_f,
                    _goal_rank,
                    _negative_g,
                    _negative_delta,
                    _tie,
                    key,
                    version,
                ) = heapq.heappop(open_heap)

                record = records[key]
                if version != record.version or stored_f != record.stored_f:
                    stats["stale_open_entries"] = int(stats["stale_open_entries"]) + 1
                    continue

                stats["partial_expansions"] = int(stats["partial_expansions"]) + 1
                record.expansion_count += 1

                if verbose:
                    log.append(
                        "EPEA* pop "
                        f"g={record.g} h={record.h} "
                        f"target_df={record.target_delta_f} F={record.stored_f} "
                        f"finished={record.finished_mask:#x}"
                    )

                if self._goal_test(record):
                    path = self._reconstruct(record.key, records)
                    true_cost, individual_costs = self._permanent_arrival_cost(path)
                    if true_cost != record.g:
                        raise AssertionError(
                            f"Internal EPEA* g={record.g} but reconstructed SOC={true_cost}"
                        )
                    stats.update(
                        status="solution",
                        optimal=True,
                        final_cost=true_cost,
                        solution_depth=len(path) - 1,
                        individual_costs=individual_costs,
                    )
                    return self._pack_solution(path), self._finish_stats(stats, started)

                if not record.already_expanded:
                    self._prepare_osf(record, stats)
                    record.already_expanded = True
                    stats["full_expansions"] = int(stats["full_expansions"]) + 1

                    if not record.achievable_delta_fs:
                        # No legal individual operators for at least one agent.
                        continue

                    # For SIC on reachable unweighted graphs, zero is normally
                    # achievable. Use the true minimum to remain robust.
                    record.target_delta_f = record.achievable_delta_fs[0]

                stats["operator_selection_calls"] = (
                    int(stats["operator_selection_calls"]) + 1
                )
                current_target = record.target_delta_f
                stats["max_target_delta_f"] = max(
                    int(stats["max_target_delta_f"]), current_target
                )

                for successor_config, successor_mask, step_cost in self._generate_target_children(
                    record, current_target, stats
                ):
                    self._check_deadline_periodically()
                    stats["complete_joint_assignments"] = (
                        int(stats["complete_joint_assignments"]) + 1
                    )
                    stats["successors_generated"] = int(stats["successors_generated"]) + 1

                    successor_key = (successor_config, successor_mask)
                    new_g = record.g + step_cost
                    successor_record = records.get(successor_key)

                    if successor_record is None:
                        successor_record = _Record(
                            config=successor_config,
                            finished_mask=successor_mask,
                            g=new_g,
                            h=self._heuristic(successor_config, successor_mask),
                            parent=record.key,
                        )
                        records[successor_key] = successor_record
                        stats["generated_standard_states"] = (
                            int(stats["generated_standard_states"]) + 1
                        )
                        stats["generated"] = int(stats["generated_standard_states"])
                        stats["explored"] = int(stats["generated_standard_states"])
                        push(successor_record)
                    else:
                        stats["closed_list_hits"] = int(stats["closed_list_hits"]) + 1
                        stats["duplicate_successors"] = (
                            int(stats["duplicate_successors"]) + 1
                        )
                        if new_g < successor_record.g:
                            was_expanded = successor_record.expansion_count > 0
                            successor_record.g = new_g
                            successor_record.parent = record.key
                            successor_record.clear_expansion_data()
                            push(successor_record, is_reopen=was_expanded)

                # Reinsert the parent at the next achievable delta-f, as in
                # AStarWithPartialExpansion. Achievability is the OSF's
                # individual-operator test; all joint combinations at the
                # current target have now been exhausted.
                next_target = self._next_achievable_delta(
                    record.achievable_delta_fs, current_target
                )
                if next_target is not None:
                    record.target_delta_f = next_target
                    stats["target_delta_advances"] = (
                        int(stats["target_delta_advances"]) + 1
                    )
                    stats["parent_reinsertions"] = (
                        int(stats["parent_reinsertions"]) + 1
                    )
                    push(record)
                else:
                    # Match WorldStateForPartialExpansion.Clear(): release the
                    # potentially large OSF tables after the last expansion.
                    record.operators = None
                    record.suffix_possible = None

            stats.update(status="no_solution", optimal=True)
            return None, self._finish_stats(stats, started)

        except _SearchTimeout:
            stats.update(status="timeout", optimal=False, timed_out=True)
            return None, self._finish_stats(stats, started)
        finally:
            self._deadline = None

    # ------------------------------------------------------------------
    # EPEA* operator-selection function
    # ------------------------------------------------------------------

    def _prepare_osf(self, record: _Record, stats: Dict[str, object]) -> None:
        """Compute single-agent delta-f tables and suffix feasibility DP."""
        self._check_deadline()
        per_agent: List[Tuple[_Operator, ...]] = []

        for i in range(self.num_agents):
            self._check_deadline_periodically()
            source = record.config[i]
            goal = self.goal_config[i]
            finished = bool(record.finished_mask & (1 << i))
            h_before = 0 if finished else self.dist_to_goal[i].get(source, _UNREACHABLE)

            operators: List[_Operator] = []
            if finished:
                # Finished agents are committed to permanent goal waiting.
                if source != goal:
                    raise AssertionError("Finished agent is not at its goal")
                operators.append(
                    _Operator(
                        target=source,
                        next_finished=True,
                        step_cost=0,
                        delta_f=0,
                    )
                )
                stats["individual_operators_considered"] = (
                    int(stats["individual_operators_considered"]) + 1
                )
                stats["individual_operators_legal"] = (
                    int(stats["individual_operators_legal"]) + 1
                )
            else:
                for target in self.moves[source]:
                    self._check_deadline_periodically()
                    stats["individual_operators_considered"] = (
                        int(stats["individual_operators_considered"]) + 1
                    )
                    h_after_active = self.dist_to_goal[i].get(target, _UNREACHABLE)
                    if h_after_active >= _UNREACHABLE:
                        continue

                    # Stay active. This includes temporary goal visits and
                    # temporary waits at the goal; each elapsed step costs one.
                    operators.append(
                        _Operator(
                            target=target,
                            next_finished=False,
                            step_cost=1,
                            delta_f=1 + h_after_active - h_before,
                        )
                    )
                    stats["individual_operators_legal"] = (
                        int(stats["individual_operators_legal"]) + 1
                    )

                    if target == goal:
                        # Commit permanently. If already at the goal and waiting,
                        # the commitment time is the current time, so the step
                        # costs zero. Reaching the goal from elsewhere costs one.
                        finish_step_cost = 0 if source == goal else 1
                        operators.append(
                            _Operator(
                                target=target,
                                next_finished=True,
                                step_cost=finish_step_cost,
                                delta_f=finish_step_cost - h_before,
                            )
                        )
                        stats["individual_operators_legal"] = (
                            int(stats["individual_operators_legal"]) + 1
                        )

            # Consistent SIC should make all deltas nonnegative. Keep a hard
            # assertion because EPEA*'s suffix DP relies on that property.
            for operator in operators:
                if operator.delta_f < 0:
                    raise AssertionError(
                        "Negative delta-f encountered; the SIC heuristic should be consistent"
                    )

            # Exact duplicates may occur only in unusual graph encodings. Keep
            # the distinct (target, finished, cost, delta) operators.
            operators = list(dict.fromkeys(operators))
            operators.sort(
                key=lambda op: (
                    op.delta_f,
                    op.target != goal,
                    not op.next_finished,
                    op.target == source,
                    repr(op.target),
                )
            )
            if not operators:
                record.operators = tuple()
                record.suffix_possible = tuple()
                record.achievable_delta_fs = tuple()
                return
            per_agent.append(tuple(operators))

        # suffix_possible[i] is the set of delta-f sums achievable using agents
        # i..n-1. This is the direct Python counterpart of fLookup plus the
        # recursive existsChildForF method in WorldStateForPartialExpansion.
        suffix: List[Set[int]] = [set() for _ in range(self.num_agents + 1)]
        suffix[self.num_agents].add(0)
        for i in range(self.num_agents - 1, -1, -1):
            self._check_deadline_periodically()
            values = suffix[i]
            for operator in per_agent[i]:
                for remaining in suffix[i + 1]:
                    self._check_deadline_periodically()
                    values.add(operator.delta_f + remaining)

        record.operators = tuple(per_agent)
        record.suffix_possible = tuple(frozenset(values) for values in suffix)
        record.achievable_delta_fs = tuple(sorted(suffix[0]))

    def _generate_target_children(
        self,
        record: _Record,
        target_delta_f: int,
        stats: Dict[str, object],
    ) -> Iterator[Tuple[JointConfig, int, int]]:
        """Generate only joint operators with the requested total delta-f."""
        operators = record.operators
        suffix_possible = record.suffix_possible
        if operators is None or suffix_possible is None:
            raise AssertionError("OSF tables are missing")
        if not operators:
            return

        assigned: List[Optional[Vertex]] = [None] * self.num_agents
        occupied: Set[Vertex] = set()

        def recurse(
            agent_index: int,
            remaining_delta: int,
            next_mask: int,
            accumulated_cost: int,
        ) -> Iterator[Tuple[JointConfig, int, int]]:
            self._check_deadline_periodically()
            stats["operator_nodes_expanded"] = (
                int(stats["operator_nodes_expanded"]) + 1
            )

            if agent_index == self.num_agents:
                if remaining_delta == 0:
                    yield tuple(assigned), next_mask, accumulated_cost  # type: ignore[arg-type]
                return

            if remaining_delta not in suffix_possible[agent_index]:
                stats["osf_suffix_prunes"] = int(stats["osf_suffix_prunes"]) + 1
                return

            source = record.config[agent_index]
            for operator in operators[agent_index]:
                self._check_deadline_periodically()
                delta = operator.delta_f
                if delta > remaining_delta:
                    continue
                if remaining_delta - delta not in suffix_possible[agent_index + 1]:
                    stats["osf_suffix_prunes"] = int(stats["osf_suffix_prunes"]) + 1
                    continue

                target = operator.target
                if target in occupied:
                    stats["collision_prunes"] = int(stats["collision_prunes"]) + 1
                    continue

                swap = False
                for previous in range(agent_index):
                    previous_target = assigned[previous]
                    if (
                        previous_target == source
                        and target == record.config[previous]
                        and target != source
                    ):
                        swap = True
                        break
                if swap:
                    stats["collision_prunes"] = int(stats["collision_prunes"]) + 1
                    continue

                assigned[agent_index] = target
                occupied.add(target)
                mask = next_mask
                if operator.next_finished:
                    mask |= 1 << agent_index
                else:
                    mask &= ~(1 << agent_index)

                yield from recurse(
                    agent_index + 1,
                    remaining_delta - delta,
                    mask,
                    accumulated_cost + operator.step_cost,
                )

                occupied.remove(target)
                assigned[agent_index] = None

        yield from recurse(0, target_delta_f, record.finished_mask, 0)

    @staticmethod
    def _next_achievable_delta(
        achievable: Sequence[int], current: int
    ) -> Optional[int]:
        for value in achievable:
            if value > current:
                return value
        return None

    # ------------------------------------------------------------------
    # Costs, heuristic, validation, and reconstruction
    # ------------------------------------------------------------------

    def _heuristic(self, config: JointConfig, finished_mask: int) -> int:
        total = 0
        for i, vertex in enumerate(config):
            if finished_mask & (1 << i):
                continue
            distance = self.dist_to_goal[i].get(vertex)
            if distance is None:
                return _UNREACHABLE
            total += distance
        return total

    def _goal_test(self, record: _Record) -> bool:
        return (
            record.finished_mask == self.all_finished_mask
            and record.config == self.goal_config
        )

    def _reconstruct(
        self,
        goal_key: StateKey,
        records: Dict[StateKey, _Record],
    ) -> JointPath:
        path: JointPath = []
        key: Optional[StateKey] = goal_key
        seen: Set[StateKey] = set()
        while key is not None:
            self._check_deadline_periodically()
            if key in seen:
                raise RuntimeError("A parent cycle was created in EPEA*")
            seen.add(key)
            record = records[key]
            path.append(record.config)
            key = record.parent
        path.reverse()
        return path

    def path_cost(self, path: Sequence[JointConfig]) -> int:
        """Return permanent-arrival SOC for a complete joint path."""
        return self._permanent_arrival_cost(path)[0]

    def _permanent_arrival_cost(
        self, path: Sequence[JointConfig]
    ) -> Tuple[int, List[int]]:
        if not path:
            raise ValueError("path must contain at least one joint configuration")
        individual: List[int] = []
        final_time = len(path) - 1
        for i in range(self.num_agents):
            goal = self.goal_config[i]
            last_non_goal = -1
            for t, config in enumerate(path):
                if config[i] != goal:
                    last_non_goal = t
            arrival = 0 if last_non_goal < 0 else last_non_goal + 1
            if arrival > final_time:
                raise ValueError("path does not end with every agent at its goal")
            individual.append(arrival)
        return sum(individual), individual

    def validate_joint_path(self, path: Sequence[JointConfig]) -> bool:
        if (
            not path
            or tuple(path[0]) != self.start_config
            or tuple(path[-1]) != self.goal_config
        ):
            return False
        for q_from, q_to in zip(path, path[1:]):
            if len(q_from) != self.num_agents or len(q_to) != self.num_agents:
                return False
            if len(set(q_to)) != self.num_agents:
                return False
            for i in range(self.num_agents):
                if q_to[i] != q_from[i] and q_to[i] not in self.graph[q_from[i]]:
                    return False
            for i in range(self.num_agents):
                for j in range(i + 1, self.num_agents):
                    if (
                        q_from[i] == q_to[j]
                        and q_from[j] == q_to[i]
                        and q_from[i] != q_to[i]
                    ):
                        return False
        return True

    def unpack_joint_path(self, solution: Solution) -> JointPath:
        if not solution:
            return [tuple()]
        if len(solution) != 1:
            raise ValueError("An EPEA* solution must contain one joint path")
        return next(iter(solution.values()))

    def individual_paths(self, solution: Solution) -> Dict[int, List[Vertex]]:
        path = self.unpack_joint_path(solution)
        return {
            agent: [config[i] for config in path]
            for i, agent in enumerate(self.agents)
        }

    def _pack_solution(self, path: JointPath) -> Solution:
        return {frozenset(self.agents): path}

    # ------------------------------------------------------------------
    # Graph and deadline helpers
    # ------------------------------------------------------------------

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        reverse = {vertex: [] for vertex in self.graph}
        for source, neighbors in self.graph.items():
            for target in neighbors:
                reverse.setdefault(target, []).append(source)
        return reverse

    def _compute_distances_to_goal(self, goal: Vertex) -> Dict[Vertex, int]:
        distances = {goal: 0}
        queue = deque([goal])
        while queue:
            vertex = queue.popleft()
            for predecessor in self.reverse_graph.get(vertex, ()):  # directed-safe
                if predecessor in distances:
                    continue
                distances[predecessor] = distances[vertex] + 1
                queue.append(predecessor)
        return distances

    def _check_deadline(self) -> None:
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            raise _SearchTimeout

    def _check_deadline_periodically(self) -> None:
        self._inner_operations += 1
        if self._inner_operations % self.deadline_check_interval == 0:
            self._check_deadline()

    def _finish_stats(
        self, stats: Dict[str, object], started: float
    ) -> Dict[str, object]:
        now = time.perf_counter()
        stats["elapsed_sec"] = now - started
        if self._deadline is not None and now > self._deadline:
            stats["timeout_overrun_sec"] = now - self._deadline
        stats["total_expansions"] = (
            int(stats["partial_expansions"])
            + int(stats["operator_nodes_expanded"])
        )
        return stats

    @staticmethod
    def _normalize_objective(value: str) -> str:
        key = value.strip().lower().replace("-", "_").replace(" ", "_")
        if key in {"soc", "sum_of_costs", "sum_of_cost", "sum_of_loss", "sol", "loss"}:
            return "soc"
        if key in {"makespan", "mksp"}:
            return "makespan"
        raise ValueError("objective must be SOC/sum_of_costs")


# Common spellings used in benchmark code.
EPEA = EPEAStar
EPEAstar = EPEAStar


__all__ = [
    "EPEA",
    "EPEAStar",
    "EPEAstar",
    "JointConfig",
    "JointPath",
    "MetaAgent",
    "Solution",
    "Vertex",
]
