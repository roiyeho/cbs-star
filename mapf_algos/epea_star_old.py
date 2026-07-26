from __future__ import annotations

"""Enhanced Partial Expansion A* (EPEA*) for classical MAPF.

This is a compact research implementation of optimal joint-state EPEA*.
It uses the same graph / starts / goals conventions and the same solution
shape as ``LaCAM`` and ``CBSStar`` in this project::

    {frozenset(all_agent_ids): [joint_config_0, joint_config_1, ...]}

A joint configuration is ordered by sorted agent id. Waiting is added
automatically; self-loops are unnecessary.

The operator-selection function is efficient for the additive SOC objective:
it combines only individual moves whose delta-f values sum to the requested
partial-expansion layer. For makespan it uses the analogous maximum-distance
layer. In both cases, vertex and edge-swap conflicts are pruned during the
incremental construction of a joint move.

Notes
-----
* ``objective="SOC"`` matches the accumulated transition cost used by the
  supplied LaCAM* and Complete-CBS implementations: an agent pays one unless
  it is already at its goal and waits there. This is often called sum-of-loss.
* With no runtime limit, the implementation is complete and optimal for both
  supported objectives, assuming a finite unweighted graph.
* A runtime timeout returns no solution and ``stats["optimal"] == False``.
"""

from collections import deque
from dataclasses import dataclass
from typing import (
    Deque,
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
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

_INF = 10**18


class _SearchTimeout(RuntimeError):
    """Internal exception used to interrupt an operator-selection call."""


@dataclass(slots=True)
class _Record:
    """Best-known search information for one joint configuration."""

    config: JointConfig
    g: int
    h: int
    parent: Optional[JointConfig]
    next_f: Optional[int]
    version: int = 0


@dataclass(slots=True)
class _SelectionMetrics:
    """Work performed by one operator-selection call."""

    operator_nodes: int = 0
    collision_prunes: int = 0
    complete_assignments: int = 0


class EPEAStar:
    """Optimal and complete Enhanced Partial Expansion A* for MAPF.

    Parameters
    ----------
    graph:
        Adjacency list of a finite unweighted graph. Waiting is added
        automatically, so self-loops are unnecessary.
    starts, goals:
        Maps from integer agent ids to vertices. Joint configurations use
        sorted agent-id order.
    objective:
        ``"SOC"`` / ``"sum_of_loss"`` or ``"makespan"``.
    max_runtime_sec:
        Optional wall-clock limit in seconds.
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "SOC",
        max_runtime_sec: Optional[float] = None,
    ) -> None:
        self.objective = self._normalize_objective(objective)
        self.max_runtime_sec = max_runtime_sec

        if max_runtime_sec is not None and max_runtime_sec < 0:
            raise ValueError("max_runtime_sec must be nonnegative or None")

        self.starts = dict(starts)
        self.goals = dict(goals)
        if set(self.starts) != set(self.goals):
            raise ValueError("starts and goals must contain exactly the same agent ids")

        self.agents: Tuple[int, ...] = tuple(sorted(self.starts))
        self.num_agents = len(self.agents)

        if len(set(self.starts.values())) != len(self.starts):
            raise ValueError("MAPF requires distinct start vertices")
        if len(set(self.goals.values())) != len(self.goals):
            raise ValueError("This implementation assumes distinct goal vertices")

        # Normalize adjacency while preserving the provided order and removing
        # duplicate neighbors/self-loops. Waiting is handled separately.
        vertices: Set[Vertex] = set(graph)
        for nbrs in graph.values():
            vertices.update(nbrs)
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

        self.reverse_graph = self._build_reverse_graph()
        self.dist_to_goal: List[Dict[Vertex, int]] = [
            self._compute_distances_to_goal(self.goal_config[i])
            for i in range(self.num_agents)
        ]

        self._deadline: Optional[float] = None

    # ------------------------------------------------------------------
    # Main search
    # ------------------------------------------------------------------

    def solve(self, verbose: bool = False) -> Tuple[Optional[Solution], Dict[str, object]]:
        """Solve the MAPF instance and return ``(solution, statistics)``."""

        start_time = time.perf_counter()
        self._deadline = (
            start_time + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )

        stats: Dict[str, object] = {
            "status": "running",
            "algorithm": "epea_star",
            "objective": self.objective,
            "optimal": False,
            "timed_out": False,
            # One accepted OPEN pop is one EPEA* partial expansion.
            "high_level_iterations": 0,
            "partial_expansions": 0,
            "full_expansions": 0,
            "generated": 0,
            "explored": 0,
            "open_pushes": 0,
            "max_open_size": 0,
            "stale_open_entries": 0,
            "operator_selection_calls": 0,
            "generator_calls": 0,
            "operator_nodes_expanded": 0,
            "complete_joint_assignments": 0,
            "collision_prunes": 0,
            "successors_generated": 0,
            "duplicate_successors": 0,
            "reopened": 0,
            # Compatibility fields used by the existing benchmark scripts.
            "ct_expansions": None,
            "low_level_calls": 0,
            "low_level_expansions": 0,
            "low_level_time_sec": 0.0,
            "total_expansions": 0,
            "final_cost": None,
            "elapsed_sec": 0.0,
            "log": [],
        }
        log: List[str] = stats["log"]  # type: ignore[assignment]

        if self.num_agents == 0:
            elapsed = time.perf_counter() - start_time
            stats.update(
                status="solution",
                optimal=True,
                generated=1,
                explored=1,
                open_pushes=1,
                max_open_size=1,
                final_cost=0,
                elapsed_sec=elapsed,
            )
            return {}, stats

        # If one agent cannot reach its goal even by itself, the whole MAPF
        # instance is impossible.
        if any(
            self.start_config[i] not in self.dist_to_goal[i]
            for i in range(self.num_agents)
        ):
            elapsed = time.perf_counter() - start_time
            stats.update(
                status="no_solution",
                optimal=True,
                elapsed_sec=elapsed,
            )
            return None, stats

        root_h = self.heuristic(self.start_config)
        root = _Record(
            config=self.start_config,
            g=0,
            h=root_h,
            parent=None,
            next_f=root_h,
        )

        records: Dict[JointConfig, _Record] = {self.start_config: root}
        counter = itertools.count()
        open_heap: List[Tuple[int, int, int, int, int, JointConfig]] = []

        def push(record: _Record) -> None:
            if record.next_f is None:
                return
            # Prefer smaller h, then larger g, among equal partial-expansion F.
            heapq.heappush(
                open_heap,
                (
                    record.next_f,
                    record.h,
                    -record.g,
                    next(counter),
                    record.version,
                    record.config,
                ),
            )
            stats["open_pushes"] = int(stats["open_pushes"]) + 1
            stats["max_open_size"] = max(int(stats["max_open_size"]), len(open_heap))

        push(root)
        stats["generated"] = 1
        stats["explored"] = 1

        try:
            while open_heap:
                self._check_deadline()

                target_f, _h_key, _neg_g, _tie, version, config = heapq.heappop(open_heap)
                record = records.get(config)

                if (
                    record is None
                    or record.version != version
                    or record.next_f != target_f
                ):
                    stats["stale_open_entries"] = int(stats["stale_open_entries"]) + 1
                    continue

                stats["high_level_iterations"] = int(stats["high_level_iterations"]) + 1
                stats["partial_expansions"] = int(stats["partial_expansions"]) + 1
                stats["total_expansions"] = int(stats["partial_expansions"])

                if verbose:
                    log.append(
                        f"partial expansion={stats['partial_expansions']} "
                        f"g={record.g} h={record.h} target_f={target_f} "
                        f"config={record.config}"
                    )

                # As in A*, a goal selected from OPEN has optimal g because the
                # heuristic is consistent and OPEN is ordered by the next F layer.
                if config == self.goal_config:
                    path = self._reconstruct(records, config)
                    elapsed = time.perf_counter() - start_time
                    stats.update(
                        status="solution",
                        optimal=True,
                        final_cost=record.g,
                        explored=len(records),
                        elapsed_sec=elapsed,
                    )
                    return self._pack_solution(path), stats

                stats["operator_selection_calls"] = (
                    int(stats["operator_selection_calls"]) + 1
                )
                stats["generator_calls"] = int(stats["generator_calls"]) + 1

                children, next_f, metrics = self._select_successors(
                    config=config,
                    g=record.g,
                    target_f=target_f,
                )

                stats["operator_nodes_expanded"] = (
                    int(stats["operator_nodes_expanded"]) + metrics.operator_nodes
                )
                stats["complete_joint_assignments"] = (
                    int(stats["complete_joint_assignments"]) + metrics.complete_assignments
                )
                stats["collision_prunes"] = (
                    int(stats["collision_prunes"]) + metrics.collision_prunes
                )
                stats["successors_generated"] = (
                    int(stats["successors_generated"]) + len(children)
                )

                # Reinsert the partially expanded node at its next child-f layer.
                if next_f is None:
                    record.next_f = None
                    record.version += 1
                    stats["full_expansions"] = int(stats["full_expansions"]) + 1
                else:
                    record.next_f = next_f
                    record.version += 1
                    push(record)

                for successor, step_cost, successor_h in children:
                    new_g = record.g + step_cost
                    known = records.get(successor)

                    if known is None:
                        child = _Record(
                            config=successor,
                            g=new_g,
                            h=successor_h,
                            parent=config,
                            next_f=new_g + successor_h,
                        )
                        records[successor] = child
                        stats["generated"] = int(stats["generated"]) + 1
                        stats["explored"] = len(records)
                        push(child)
                        continue

                    stats["duplicate_successors"] = (
                        int(stats["duplicate_successors"]) + 1
                    )

                    if new_g >= known.g:
                        continue

                    # A better path to a known configuration reopens it and
                    # restarts partial expansion from its new minimum f layer.
                    known.g = new_g
                    known.parent = config
                    known.next_f = new_g + known.h
                    known.version += 1
                    stats["reopened"] = int(stats["reopened"]) + 1
                    push(known)

        except _SearchTimeout:
            elapsed = time.perf_counter() - start_time
            stats.update(
                status="timeout",
                optimal=False,
                timed_out=True,
                explored=len(records),
                total_expansions=int(stats["partial_expansions"]),
                elapsed_sec=elapsed,
            )
            return None, stats

        elapsed = time.perf_counter() - start_time
        stats.update(
            status="no_solution",
            optimal=True,
            explored=len(records),
            total_expansions=int(stats["partial_expansions"]),
            elapsed_sec=elapsed,
        )
        return None, stats

    # ------------------------------------------------------------------
    # Operator selection
    # ------------------------------------------------------------------

    def _select_successors(
        self,
        config: JointConfig,
        g: int,
        target_f: int,
    ) -> Tuple[List[Tuple[JointConfig, int, int]], Optional[int], _SelectionMetrics]:
        if self.objective == "sum_of_loss":
            return self._select_soc_successors(config, g, target_f)
        return self._select_makespan_successors(config, g, target_f)

    def _select_soc_successors(
        self,
        config: JointConfig,
        g: int,
        target_f: int,
    ) -> Tuple[List[Tuple[JointConfig, int, int]], Optional[int], _SelectionMetrics]:
        """Standalone OSF for the additive sum-of-loss objective."""

        options: List[List[Tuple[Vertex, int]]] = []
        current_h_values: List[int] = []

        for i, current in enumerate(config):
            h_current = self.dist_to_goal[i].get(current, _INF)
            current_h_values.append(h_current)
            agent_options: List[Tuple[Vertex, int]] = []

            for target in self._individual_targets(current):
                h_next = self.dist_to_goal[i].get(target)
                if h_next is None:
                    continue
                step = self._agent_step_cost(i, current, target)
                delta_f = step + h_next - h_current
                if delta_f < 0:
                    raise RuntimeError("The single-agent distance heuristic is inconsistent")
                agent_options.append((target, delta_f))

            if not agent_options:
                return [], None, _SelectionMetrics()
            options.append(agent_options)

        base_f = g + sum(current_h_values)
        requested_delta = target_f - base_f

        # All sums that are possible before collision filtering.
        achievable: Set[int] = {0}
        for agent_options in options:
            achievable = {
                prefix + delta
                for prefix in achievable
                for _target, delta in agent_options
            }

        candidate_deltas = sorted(delta for delta in achievable if delta >= requested_delta)
        metrics = _SelectionMetrics()
        selected: List[JointConfig] = []
        next_f: Optional[int] = None

        for delta in candidate_deltas:
            collect = delta == requested_delta
            configs = self._enumerate_soc_layer(
                config=config,
                options=options,
                required_delta=delta,
                collect_all=collect,
                metrics=metrics,
            )

            if collect:
                selected = configs
            elif configs:
                next_f = base_f + delta
                break

        children = [
            (
                successor,
                self.edge_cost(config, successor),
                self.heuristic(successor),
            )
            for successor in selected
        ]
        return children, next_f, metrics

    def _enumerate_soc_layer(
        self,
        config: JointConfig,
        options: Sequence[Sequence[Tuple[Vertex, int]]],
        required_delta: int,
        collect_all: bool,
        metrics: _SelectionMetrics,
    ) -> List[JointConfig]:
        """Enumerate valid joint moves at one exact additive delta-f layer."""

        n = self.num_agents
        suffix_sums: List[Set[int]] = [set() for _ in range(n + 1)]
        suffix_sums[n] = {0}
        for i in range(n - 1, -1, -1):
            suffix_sums[i] = {
                delta + suffix
                for _target, delta in options[i]
                for suffix in suffix_sums[i + 1]
            }

        if required_delta not in suffix_sums[0]:
            return []

        assignment: List[Optional[Vertex]] = [None] * n
        occupied_next: Set[Vertex] = set()
        result: List[JointConfig] = []

        def dfs(i: int, accumulated_delta: int) -> bool:
            metrics.operator_nodes += 1
            if metrics.operator_nodes & 1023 == 0:
                self._check_deadline()

            if i == n:
                metrics.complete_assignments += 1
                if accumulated_delta != required_delta:
                    return False
                result.append(tuple(assignment))  # type: ignore[arg-type]
                return not collect_all

            remaining = required_delta - accumulated_delta
            if remaining not in suffix_sums[i]:
                return False

            for target, delta in options[i]:
                new_sum = accumulated_delta + delta
                residual = required_delta - new_sum
                if residual not in suffix_sums[i + 1]:
                    continue

                if target in occupied_next:
                    metrics.collision_prunes += 1
                    continue

                swap = False
                for j in range(i):
                    previous_target = assignment[j]
                    if config[i] == previous_target and config[j] == target:
                        swap = True
                        break
                if swap:
                    metrics.collision_prunes += 1
                    continue

                assignment[i] = target
                occupied_next.add(target)
                stop = dfs(i + 1, new_sum)
                occupied_next.remove(target)
                assignment[i] = None

                if stop:
                    return True

            return False

        dfs(0, 0)
        return result

    def _select_makespan_successors(
        self,
        config: JointConfig,
        g: int,
        target_f: int,
    ) -> Tuple[List[Tuple[JointConfig, int, int]], Optional[int], _SelectionMetrics]:
        """OSF for makespan, grouped by the successor's maximum distance."""

        options: List[List[Tuple[Vertex, int]]] = []
        possible_h_values: Set[int] = set()

        for i, current in enumerate(config):
            agent_options: List[Tuple[Vertex, int]] = []
            for target in self._individual_targets(current):
                h_next = self.dist_to_goal[i].get(target)
                if h_next is None:
                    continue
                agent_options.append((target, h_next))
                possible_h_values.add(h_next)
            if not agent_options:
                return [], None, _SelectionMetrics()
            options.append(agent_options)

        possible_f_values = sorted(
            g + 1 + h_value
            for h_value in possible_h_values
            if g + 1 + h_value >= target_f
        )

        metrics = _SelectionMetrics()
        selected: List[JointConfig] = []
        next_f: Optional[int] = None

        for child_f in possible_f_values:
            required_max_h = child_f - g - 1
            collect = child_f == target_f
            configs = self._enumerate_makespan_layer(
                config=config,
                options=options,
                required_max_h=required_max_h,
                collect_all=collect,
                metrics=metrics,
            )

            if collect:
                selected = configs
            elif configs:
                next_f = child_f
                break

        children = [
            (successor, 1, self.heuristic(successor))
            for successor in selected
        ]
        return children, next_f, metrics

    def _enumerate_makespan_layer(
        self,
        config: JointConfig,
        options: Sequence[Sequence[Tuple[Vertex, int]]],
        required_max_h: int,
        collect_all: bool,
        metrics: _SelectionMetrics,
    ) -> List[JointConfig]:
        """Enumerate valid joint moves with exact successor max-distance."""

        n = self.num_agents

        # Every remaining agent must have an option no larger than the target.
        suffix_can_stay_below = [True] * (n + 1)
        for i in range(n - 1, -1, -1):
            suffix_can_stay_below[i] = (
                suffix_can_stay_below[i + 1]
                and any(h <= required_max_h for _target, h in options[i])
            )
        if not suffix_can_stay_below[0]:
            return []

        assignment: List[Optional[Vertex]] = [None] * n
        occupied_next: Set[Vertex] = set()
        result: List[JointConfig] = []

        def dfs(i: int, current_max_h: int) -> bool:
            metrics.operator_nodes += 1
            if metrics.operator_nodes & 1023 == 0:
                self._check_deadline()

            if current_max_h > required_max_h:
                return False
            if i == n:
                metrics.complete_assignments += 1
                if current_max_h != required_max_h:
                    return False
                result.append(tuple(assignment))  # type: ignore[arg-type]
                return not collect_all

            for target, h_next in options[i]:
                if h_next > required_max_h:
                    continue
                if target in occupied_next:
                    metrics.collision_prunes += 1
                    continue

                swap = False
                for j in range(i):
                    previous_target = assignment[j]
                    if config[i] == previous_target and config[j] == target:
                        swap = True
                        break
                if swap:
                    metrics.collision_prunes += 1
                    continue

                assignment[i] = target
                occupied_next.add(target)
                stop = dfs(i + 1, max(current_max_h, h_next))
                occupied_next.remove(target)
                assignment[i] = None

                if stop:
                    return True

            return False

        dfs(0, -1)
        return result

    # ------------------------------------------------------------------
    # Cost, heuristic, solution, and validation helpers
    # ------------------------------------------------------------------

    def _individual_targets(self, current: Vertex) -> Iterable[Vertex]:
        yield current
        yield from self.graph[current]

    def _agent_step_cost(self, i: int, current: Vertex, target: Vertex) -> int:
        if current == self.goal_config[i] and target == self.goal_config[i]:
            return 0
        return 1

    def edge_cost(self, q_from: JointConfig, q_to: JointConfig) -> int:
        if self.objective == "makespan":
            return 1
        return sum(
            self._agent_step_cost(i, q_from[i], q_to[i])
            for i in range(self.num_agents)
        )

    def heuristic(self, config: JointConfig) -> int:
        distances = [
            self.dist_to_goal[i].get(config[i], _INF)
            for i in range(self.num_agents)
        ]
        if self.objective == "makespan":
            return max(distances, default=0)
        return sum(distances)

    def path_cost(self, path: Sequence[JointConfig]) -> int:
        return sum(
            self.edge_cost(path[t], path[t + 1])
            for t in range(len(path) - 1)
        )

    def unpack_joint_path(self, solution: Solution) -> JointPath:
        if not solution:
            return [tuple()]
        if len(solution) != 1:
            raise ValueError("An EPEA* solution must contain exactly one meta-agent")
        return next(iter(solution.values()))

    def individual_paths(self, solution: Solution) -> Dict[int, List[Vertex]]:
        path = self.unpack_joint_path(solution)
        return {
            agent: [config[i] for config in path]
            for i, agent in enumerate(self.agents)
        }

    def validate_joint_path(self, path: Sequence[JointConfig]) -> bool:
        if not path:
            return False
        if tuple(path[0]) != self.start_config or tuple(path[-1]) != self.goal_config:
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
                    if q_from[i] == q_to[j] and q_from[j] == q_to[i]:
                        return False

        return True

    # ------------------------------------------------------------------
    # Graph and bookkeeping helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_objective(value: str) -> str:
        key = value.strip().lower().replace("-", "_").replace(" ", "_")
        if key in {"soc", "sum_of_costs", "sum_of_loss", "sol", "loss"}:
            return "sum_of_loss"
        if key in {"makespan", "mksp"}:
            return "makespan"
        raise ValueError("objective must be 'SOC'/'sum_of_loss' or 'makespan'")

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        reverse = {vertex: [] for vertex in self.graph}
        for source, neighbors in self.graph.items():
            for target in neighbors:
                reverse[target].append(source)
        return reverse

    def _compute_distances_to_goal(self, goal: Vertex) -> Dict[Vertex, int]:
        distances = {goal: 0}
        queue: Deque[Vertex] = deque([goal])
        while queue:
            vertex = queue.popleft()
            for predecessor in self.reverse_graph[vertex]:
                if predecessor in distances:
                    continue
                distances[predecessor] = distances[vertex] + 1
                queue.append(predecessor)
        return distances

    def _reconstruct(
        self,
        records: Dict[JointConfig, _Record],
        goal: JointConfig,
    ) -> JointPath:
        path: JointPath = []
        current: Optional[JointConfig] = goal
        seen: Set[JointConfig] = set()

        while current is not None:
            if current in seen:
                raise RuntimeError("A parent cycle was created during EPEA* reopening")
            seen.add(current)
            path.append(current)
            current = records[current].parent

        path.reverse()
        return path

    def _pack_solution(self, path: JointPath) -> Solution:
        return {frozenset(self.agents): path}

    def _check_deadline(self) -> None:
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            raise _SearchTimeout


# A shorter alias is convenient in benchmark dispatch code.
EPEA = EPEAStar


__all__ = [
    "EPEA",
    "EPEAStar",
    "JointConfig",
    "JointPath",
    "MetaAgent",
    "Solution",
    "Vertex",
]
