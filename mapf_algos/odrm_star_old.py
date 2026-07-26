from __future__ import annotations

"""Operator-Decomposition recursive M* (ODrM*) for classical MAPF.

This module provides a compact, dependency-free research implementation of
ODrM*: recursive subdimensional expansion (rM*) combined with operator
decomposition (OD).  The public interface and returned solution shape match the
other solvers in this project::

    {frozenset(all_agent_ids): [joint_config_0, joint_config_1, ...]}

Joint configurations are ordered by sorted agent id. Waiting is added
automatically, so graph self-loops are unnecessary.

Algorithmic outline
-------------------
* Every standard joint state stores a partition of the agents that have become
  coupled through collisions.
* Agents outside a coupled group follow an individual shortest-path policy.
* Proper coupled groups follow a policy computed recursively by another ODrM*
  search restricted to that group.
* When every agent in the current recursive problem has become one group, the
  search expands the full joint neighborhood.
* Operator decomposition represents a joint move by intermediate A* nodes that
  assign one agent action at a time. This avoids generating the full Cartesian
  product in one operation.
* Newly discovered collision groups are propagated backward through predecessor
  links, causing affected standard states to be reopened.

The implementation supports the same transition-cost conventions used by the
other project solvers: ``objective='SOC'`` is sum-of-loss (an agent pays one per
transition except a wait at its goal), and ``objective='makespan'`` charges one
per complete joint timestep.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import (
    Deque,
    Dict,
    FrozenSet,
    Hashable,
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
CollisionPartition = Tuple[FrozenSet[int], ...]


class _SearchTimeout(RuntimeError):
    """Internal exception used to stop all recursive searches."""


@dataclass(slots=True)
class _StandardRecord:
    config: JointConfig
    g: int
    h: int
    parent: Optional[JointConfig]
    collision_groups: CollisionPartition = tuple()
    back_set: Set[JointConfig] = field(default_factory=set)
    version: int = 0
    expansion_count: int = 0

    @property
    def f(self) -> int:
        return self.g + self.h


@dataclass(frozen=True, slots=True)
class _IntermediateNode:
    """One operator-decomposition node for a partially assigned joint move."""

    base_config: JointConfig
    base_version: int
    assigned: Tuple[Vertex, ...]
    choices: Tuple[Tuple[Vertex, ...], ...]
    component_of: Tuple[FrozenSet[int], ...]
    fully_coupled: bool
    g: int
    h: int

    @property
    def f(self) -> int:
        return self.g + self.h


class ODrMStar:
    """Optimal and complete ODrM* solver for finite unweighted MAPF graphs.

    Parameters
    ----------
    graph:
        Adjacency list. Waiting is added automatically.
    starts, goals:
        Maps from integer agent ids to vertices. They must have identical keys.
    objective:
        ``'SOC'`` / ``'sum_of_loss'`` or ``'makespan'``.
    max_runtime_sec:
        Optional wall-clock limit shared by all recursive subsearches.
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
        self._global_index = {agent: i for i, agent in enumerate(self.agents)}

        if len(set(self.starts.values())) != len(self.starts):
            raise ValueError("MAPF requires distinct start vertices")
        if len(set(self.goals.values())) != len(self.goals):
            raise ValueError("This implementation assumes distinct goal vertices")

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

        self.reverse_graph = self._build_reverse_graph()
        self.dist_to_goal: List[Dict[Vertex, int]] = [
            self._compute_distances_to_goal(self.goal_config[i])
            for i in range(self.num_agents)
        ]

        self._deadline: Optional[float] = None
        self._policy_cache: Dict[
            Tuple[Tuple[int, ...], JointConfig], Optional[JointPath]
        ] = {}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def solve(self, verbose: bool = False) -> Tuple[Optional[Solution], Dict[str, object]]:
        start_time = time.perf_counter()
        self._deadline = (
            start_time + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )
        self._policy_cache.clear()

        stats: Dict[str, object] = {
            "status": "running",
            "algorithm": "odrm_star",
            "objective": self.objective,
            "optimal": False,
            "timed_out": False,
            # Search-node expansions across the top-level search and every
            # recursive policy search.
            "standard_expansions": 0,
            "intermediate_expansions": 0,
            "state_expansions": 0,  # alias for standard_expansions
            "high_level_iterations": 0,
            "total_expansions": 0,
            "top_level_standard_expansions": 0,
            "top_level_intermediate_expansions": 0,
            "unique_standard_states_expanded": 0,
            # Generation/open-list bookkeeping, aggregated over recursion.
            "generated": 0,
            "generated_standard_states": 0,
            "generated_intermediate_nodes": 0,
            "top_level_generated_standard_states": 0,
            "explored": 0,
            "open_pushes": 0,
            "max_open_size": 0,
            "stale_open_entries": 0,
            "duplicate_successors": 0,
            "successors_generated": 0,
            "collision_prunes": 0,
            # Recursive M* work.
            "recursive_calls": 0,
            "policy_searches": 0,
            "policy_cache_hits": 0,
            "policy_cache_misses": 0,
            "max_recursion_depth": 0,
            # Collision-set/backpropagation work.
            "backprop_calls": 0,
            "collision_group_updates": 0,
            "backpropagated_records": 0,
            "reopened": 0,
            "max_collision_group_size": 0,
            "full_joint_standard_expansions": 0,
            "subdimensional_standard_expansions": 0,
            "decoupled_standard_expansions": 0,
            # Compatibility with the existing benchmark schema.
            "ct_expansions": None,
            "low_level_calls": 0,
            "low_level_expansions": 0,
            "low_level_time_sec": 0.0,
            "generator_calls": 0,
            "operator_nodes_expanded": 0,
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
                generated_standard_states=1,
                top_level_generated_standard_states=1,
                explored=1,
                final_cost=0,
                elapsed_sec=elapsed,
            )
            return {}, stats

        if any(
            self.start_config[i] not in self.dist_to_goal[i]
            for i in range(self.num_agents)
        ):
            elapsed = time.perf_counter() - start_time
            stats.update(status="no_solution", optimal=True, elapsed_sec=elapsed)
            return None, stats

        path: Optional[JointPath] = None
        timed_out = False
        try:
            path = self._search_subset(
                global_indices=tuple(range(self.num_agents)),
                start=self.start_config,
                depth=0,
                stats=stats,
                verbose=verbose,
                top_level=True,
            )
        except _SearchTimeout:
            timed_out = True

        elapsed = time.perf_counter() - start_time
        stats["elapsed_sec"] = elapsed
        stats["timed_out"] = timed_out
        stats["state_expansions"] = stats["standard_expansions"]
        stats["high_level_iterations"] = (
            int(stats["standard_expansions"])
            + int(stats["intermediate_expansions"])
        )
        stats["operator_nodes_expanded"] = stats["intermediate_expansions"]
        stats["total_expansions"] = stats["high_level_iterations"]
        stats["generated"] = stats["generated_standard_states"]

        if timed_out:
            stats["status"] = "timeout"
            stats["optimal"] = False
            return None, stats

        if path is None:
            stats["status"] = "no_solution"
            stats["optimal"] = True
            return None, stats

        stats["status"] = "solution"
        stats["optimal"] = True
        stats["final_cost"] = self.path_cost(path)
        return self._pack_solution(path), stats

    # ------------------------------------------------------------------
    # Recursive ODrM* search
    # ------------------------------------------------------------------

    def _search_subset(
        self,
        global_indices: Tuple[int, ...],
        start: JointConfig,
        depth: int,
        stats: Dict[str, object],
        verbose: bool,
        top_level: bool,
    ) -> Optional[JointPath]:
        """Run one ODrM* search for a fixed subset of global agent indices."""

        self._check_deadline()
        stats["recursive_calls"] = int(stats["recursive_calls"]) + 1
        stats["max_recursion_depth"] = max(
            int(stats["max_recursion_depth"]), depth
        )

        n = len(global_indices)
        goals = tuple(self.goal_config[i] for i in global_indices)

        if n == 0:
            return [tuple()]
        if start == goals:
            return [start]
        if n == 1:
            return self._single_agent_path(global_indices[0], start[0])

        def heuristic(config: JointConfig) -> int:
            distances = [
                self.dist_to_goal[global_indices[i]].get(config[i], _INF)
                for i in range(n)
            ]
            if self.objective == "makespan":
                return max(distances, default=0)
            return sum(distances)

        def effective_heuristic(
            base: JointConfig,
            assigned: Tuple[Vertex, ...],
        ) -> int:
            distances = []
            for local_i in range(n):
                vertex = assigned[local_i] if local_i < len(assigned) else base[local_i]
                distances.append(
                    self.dist_to_goal[global_indices[local_i]].get(vertex, _INF)
                )
            if self.objective == "makespan":
                return max(distances, default=0)
            return sum(distances)

        def agent_step_cost(local_i: int, source: Vertex, target: Vertex) -> int:
            if self.objective == "makespan":
                return 0
            goal = goals[local_i]
            return 0 if source == goal and target == goal else 1

        root = _StandardRecord(
            config=start,
            g=0,
            h=heuristic(start),
            parent=None,
        )
        records: Dict[JointConfig, _StandardRecord] = {start: root}
        ever_expanded: Set[JointConfig] = set()
        counter = itertools.count()
        # Entry: (f, h, -g, kind_rank, tie, payload)
        # kind_rank keeps standard nodes before intermediate nodes on exact ties.
        open_heap: List[Tuple[int, int, int, int, int, object]] = []

        def account_open_size() -> None:
            stats["max_open_size"] = max(int(stats["max_open_size"]), len(open_heap))

        def push_standard(record: _StandardRecord, *, is_reopen: bool = False) -> None:
            record.version += 1
            heapq.heappush(
                open_heap,
                (
                    record.f,
                    record.h,
                    -record.g,
                    0,
                    next(counter),
                    (record.config, record.version),
                ),
            )
            stats["open_pushes"] = int(stats["open_pushes"]) + 1
            if is_reopen:
                stats["reopened"] = int(stats["reopened"]) + 1
            account_open_size()

        def push_intermediate(node: _IntermediateNode) -> None:
            heapq.heappush(
                open_heap,
                (
                    node.f,
                    node.h,
                    -node.g,
                    1,
                    next(counter),
                    node,
                ),
            )
            stats["open_pushes"] = int(stats["open_pushes"]) + 1
            stats["generated_intermediate_nodes"] = (
                int(stats["generated_intermediate_nodes"]) + 1
            )
            account_open_size()

        push_standard(root)
        stats["generated_standard_states"] = int(stats["generated_standard_states"]) + 1
        stats["explored"] = int(stats["explored"]) + 1
        if top_level:
            stats["top_level_generated_standard_states"] = 1

        def backpropagate(start_config: JointConfig, incoming: FrozenSet[int]) -> None:
            if len(incoming) < 2:
                return
            stats["backprop_calls"] = int(stats["backprop_calls"]) + 1
            stack: List[Tuple[JointConfig, FrozenSet[int]]] = [(start_config, incoming)]

            while stack:
                self._check_deadline()
                config, group = stack.pop()
                record = records[config]
                updated = self._add_collision_group(record.collision_groups, group)
                if updated == record.collision_groups:
                    continue

                record.collision_groups = updated
                stats["collision_group_updates"] = (
                    int(stats["collision_group_updates"]) + 1
                )
                stats["backpropagated_records"] = (
                    int(stats["backpropagated_records"]) + 1
                )
                stats["max_collision_group_size"] = max(
                    int(stats["max_collision_group_size"]),
                    max((len(g) for g in updated), default=0),
                )
                push_standard(record, is_reopen=record.expansion_count > 0)

                for predecessor in record.back_set:
                    for propagated_group in updated:
                        stack.append((predecessor, propagated_group))

        while open_heap:
            self._check_deadline()
            _f, _h, _neg_g, kind_rank, _tie, payload = heapq.heappop(open_heap)

            if kind_rank == 0:
                config, version = payload  # type: ignore[misc]
                record = records[config]
                if version != record.version:
                    stats["stale_open_entries"] = int(stats["stale_open_entries"]) + 1
                    continue

                record.expansion_count += 1
                stats["standard_expansions"] = int(stats["standard_expansions"]) + 1
                if top_level:
                    stats["top_level_standard_expansions"] = (
                        int(stats["top_level_standard_expansions"]) + 1
                    )
                if config not in ever_expanded:
                    ever_expanded.add(config)
                    stats["unique_standard_states_expanded"] = (
                        int(stats["unique_standard_states_expanded"]) + 1
                    )

                fully_coupled = (
                    len(record.collision_groups) == 1
                    and len(record.collision_groups[0]) == n
                )
                if not record.collision_groups:
                    stats["decoupled_standard_expansions"] = (
                        int(stats["decoupled_standard_expansions"]) + 1
                    )
                elif fully_coupled:
                    stats["full_joint_standard_expansions"] = (
                        int(stats["full_joint_standard_expansions"]) + 1
                    )
                else:
                    stats["subdimensional_standard_expansions"] = (
                        int(stats["subdimensional_standard_expansions"]) + 1
                    )

                if verbose and top_level:
                    log: List[str] = stats["log"]  # type: ignore[assignment]
                    pretty_groups = [
                        [self.agents[global_indices[i]] for i in sorted(group)]
                        for group in record.collision_groups
                    ]
                    log.append(
                        f"ODrM* expand standard g={record.g} h={record.h} "
                        f"f={record.f} groups={pretty_groups}"
                    )

                if record.config == goals:
                    return self._backtrack(record, records)

                choices, component_of = self._expansion_choices(
                    global_indices=global_indices,
                    config=record.config,
                    collision_groups=record.collision_groups,
                    fully_coupled=fully_coupled,
                    depth=depth,
                    stats=stats,
                    verbose=verbose,
                )
                if choices is None:
                    # A proper recursive collision group is infeasible from this
                    # configuration. This standard state has no valid successor
                    # under its current coupled policy.
                    continue

                stats["generator_calls"] = int(stats["generator_calls"]) + 1
                initial = _IntermediateNode(
                    base_config=record.config,
                    base_version=record.version,
                    assigned=tuple(),
                    choices=choices,
                    component_of=component_of,
                    fully_coupled=fully_coupled,
                    g=record.g,
                    h=record.h,
                )
                push_intermediate(initial)
                continue

            node = payload
            assert isinstance(node, _IntermediateNode)
            base_record = records[node.base_config]
            if node.base_version != base_record.version:
                stats["stale_open_entries"] = int(stats["stale_open_entries"]) + 1
                continue

            stats["intermediate_expansions"] = (
                int(stats["intermediate_expansions"]) + 1
            )
            if top_level:
                stats["top_level_intermediate_expansions"] = (
                    int(stats["top_level_intermediate_expansions"]) + 1
                )

            local_i = len(node.assigned)
            if local_i >= n:
                raise RuntimeError("Malformed operator-decomposition node")

            for target in node.choices[local_i]:
                self._check_deadline()
                conflict_with: Optional[int] = None
                for j, other_target in enumerate(node.assigned):
                    if target == other_target:
                        conflict_with = j
                        break
                    if (
                        node.base_config[local_i] == other_target
                        and node.base_config[j] == target
                    ):
                        conflict_with = j
                        break

                if conflict_with is not None:
                    stats["collision_prunes"] = int(stats["collision_prunes"]) + 1
                    if not node.fully_coupled:
                        group_i = node.component_of[local_i]
                        group_j = node.component_of[conflict_with]
                        if group_i != group_j:
                            backpropagate(
                                node.base_config,
                                frozenset(set(group_i) | set(group_j)),
                            )
                    continue

                assigned = node.assigned + (target,)
                if self.objective == "makespan":
                    next_g = node.g + (1 if len(assigned) == n else 0)
                else:
                    next_g = node.g + agent_step_cost(
                        local_i,
                        node.base_config[local_i],
                        target,
                    )

                next_h = effective_heuristic(node.base_config, assigned)

                if len(assigned) < n:
                    push_intermediate(
                        _IntermediateNode(
                            base_config=node.base_config,
                            base_version=node.base_version,
                            assigned=assigned,
                            choices=node.choices,
                            component_of=node.component_of,
                            fully_coupled=node.fully_coupled,
                            g=next_g,
                            h=next_h,
                        )
                    )
                    continue

                successor = assigned
                stats["successors_generated"] = (
                    int(stats["successors_generated"]) + 1
                )
                successor_record = records.get(successor)
                if successor_record is None:
                    successor_record = _StandardRecord(
                        config=successor,
                        g=_INF,
                        h=heuristic(successor),
                        parent=None,
                    )
                    records[successor] = successor_record
                    stats["generated_standard_states"] = (
                        int(stats["generated_standard_states"]) + 1
                    )
                    stats["explored"] = int(stats["explored"]) + 1
                    if top_level:
                        stats["top_level_generated_standard_states"] = (
                            int(stats["top_level_generated_standard_states"]) + 1
                        )
                else:
                    stats["duplicate_successors"] = (
                        int(stats["duplicate_successors"]) + 1
                    )

                successor_record.back_set.add(node.base_config)
                for group in successor_record.collision_groups:
                    backpropagate(node.base_config, group)

                if next_g < successor_record.g:
                    was_expanded = successor_record.expansion_count > 0
                    successor_record.g = next_g
                    successor_record.parent = node.base_config
                    push_standard(successor_record, is_reopen=was_expanded)

        return None

    def _expansion_choices(
        self,
        global_indices: Tuple[int, ...],
        config: JointConfig,
        collision_groups: CollisionPartition,
        fully_coupled: bool,
        depth: int,
        stats: Dict[str, object],
        verbose: bool,
    ) -> Tuple[
        Optional[Tuple[Tuple[Vertex, ...], ...]],
        Tuple[FrozenSet[int], ...],
    ]:
        """Return per-agent OD choices and each agent's current component."""

        n = len(global_indices)
        all_local = frozenset(range(n))
        if fully_coupled:
            choices = tuple(
                tuple(self._ordered_all_moves(global_indices[i], config[i]))
                for i in range(n)
            )
            component_of = tuple(all_local for _ in range(n))
            return choices, component_of

        groups = list(collision_groups)
        covered = set().union(*groups) if groups else set()
        groups.extend(frozenset((i,)) for i in range(n) if i not in covered)
        groups.sort(key=lambda group: min(group))

        fixed_targets: List[Optional[Vertex]] = [None] * n
        component_of_list: List[Optional[FrozenSet[int]]] = [None] * n

        for group in groups:
            local_members = tuple(sorted(group))
            for local_i in local_members:
                component_of_list[local_i] = group

            if len(group) == 1:
                local_i = local_members[0]
                global_i = global_indices[local_i]
                fixed_targets[local_i] = self._policy_move(global_i, config[local_i])
                continue

            subgroup_global = tuple(global_indices[i] for i in local_members)
            subgroup_start = tuple(config[i] for i in local_members)
            path = self._recursive_policy_path(
                subgroup_global,
                subgroup_start,
                depth + 1,
                stats,
                verbose,
            )
            if path is None:
                return None, tuple(
                    component if component is not None else frozenset((i,))
                    for i, component in enumerate(component_of_list)
                )
            step = path[1] if len(path) > 1 else path[0]
            for offset, local_i in enumerate(local_members):
                fixed_targets[local_i] = step[offset]

        assert all(target is not None for target in fixed_targets)
        assert all(component is not None for component in component_of_list)
        choices = tuple((target,) for target in fixed_targets if target is not None)
        component_of = tuple(
            component for component in component_of_list if component is not None
        )
        return choices, component_of

    def _recursive_policy_path(
        self,
        global_indices: Tuple[int, ...],
        start: JointConfig,
        depth: int,
        stats: Dict[str, object],
        verbose: bool,
    ) -> Optional[JointPath]:
        key = (global_indices, start)
        cached = self._policy_cache.get(key, ...)
        if cached is not ...:
            stats["policy_cache_hits"] = int(stats["policy_cache_hits"]) + 1
            return cached  # type: ignore[return-value]

        stats["policy_cache_misses"] = int(stats["policy_cache_misses"]) + 1
        stats["policy_searches"] = int(stats["policy_searches"]) + 1
        path = self._search_subset(
            global_indices=global_indices,
            start=start,
            depth=depth,
            stats=stats,
            verbose=verbose,
            top_level=False,
        )
        self._policy_cache[key] = path
        return path

    # ------------------------------------------------------------------
    # Collision partitions
    # ------------------------------------------------------------------

    @staticmethod
    def _canonical_partition(groups: Sequence[FrozenSet[int]]) -> CollisionPartition:
        filtered = [frozenset(group) for group in groups if len(group) >= 2]
        filtered.sort(key=lambda group: (min(group), len(group), tuple(sorted(group))))
        return tuple(filtered)

    @classmethod
    def _add_collision_group(
        cls,
        partition: CollisionPartition,
        incoming: FrozenSet[int],
    ) -> CollisionPartition:
        """Add a group, merging every existing group that overlaps it."""

        if len(incoming) < 2:
            return partition
        merged = set(incoming)
        remaining = list(partition)

        while True:
            untouched: List[FrozenSet[int]] = []
            changed = False
            for group in remaining:
                if merged.intersection(group):
                    old_size = len(merged)
                    merged.update(group)
                    changed = changed or len(merged) != old_size
                else:
                    untouched.append(group)
            remaining = untouched
            if not changed:
                break

        updated = cls._canonical_partition(
            [*remaining, frozenset(merged)]
        )
        return partition if updated == partition else updated

    # ------------------------------------------------------------------
    # Single-agent policies and graph helpers
    # ------------------------------------------------------------------

    def _policy_move(self, global_i: int, current: Vertex) -> Vertex:
        goal = self.goal_config[global_i]
        if current == goal:
            return current
        current_distance = self.dist_to_goal[global_i].get(current, _INF)
        for neighbor in self.graph[current]:
            if self.dist_to_goal[global_i].get(neighbor, _INF) == current_distance - 1:
                return neighbor
        raise RuntimeError(
            f"No optimal-policy move for agent {self.agents[global_i]} at {current!r}"
        )

    def _ordered_all_moves(self, global_i: int, current: Vertex) -> List[Vertex]:
        moves = [current] + list(self.graph[current])
        order = {vertex: index for index, vertex in enumerate(moves)}
        moves.sort(
            key=lambda vertex: (
                self.dist_to_goal[global_i].get(vertex, _INF),
                order[vertex],
            )
        )
        return moves

    def _single_agent_path(self, global_i: int, start: Vertex) -> Optional[JointPath]:
        if start not in self.dist_to_goal[global_i]:
            return None
        path: JointPath = [(start,)]
        current = start
        while current != self.goal_config[global_i]:
            self._check_deadline()
            current = self._policy_move(global_i, current)
            path.append((current,))
        return path

    def edge_cost(self, q_from: JointConfig, q_to: JointConfig) -> int:
        if self.objective == "makespan":
            return 1
        return sum(
            0
            if q_from[i] == self.goal_config[i] and q_to[i] == self.goal_config[i]
            else 1
            for i in range(self.num_agents)
        )

    def path_cost(self, path: Sequence[JointConfig]) -> int:
        return sum(
            self.edge_cost(path[t], path[t + 1])
            for t in range(len(path) - 1)
        )

    def unpack_joint_path(self, solution: Solution) -> JointPath:
        if not solution:
            return [tuple()]
        if len(solution) != 1:
            raise ValueError("An ODrM* solution must contain exactly one meta-agent")
        return next(iter(solution.values()))

    def individual_paths(self, solution: Solution) -> Dict[int, List[Vertex]]:
        path = self.unpack_joint_path(solution)
        return {
            agent: [config[i] for config in path]
            for i, agent in enumerate(self.agents)
        }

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
                    if q_from[i] == q_to[j] and q_from[j] == q_to[i]:
                        return False
        return True

    @staticmethod
    def _backtrack(
        goal_record: _StandardRecord,
        records: Dict[JointConfig, _StandardRecord],
    ) -> JointPath:
        path: JointPath = []
        config: Optional[JointConfig] = goal_record.config
        seen: Set[JointConfig] = set()
        while config is not None:
            if config in seen:
                raise RuntimeError("A parent cycle was created in ODrM*")
            seen.add(config)
            path.append(config)
            config = records[config].parent
        path.reverse()
        return path

    def _pack_solution(self, path: JointPath) -> Solution:
        return {frozenset(self.agents): path}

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

    def _check_deadline(self) -> None:
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            raise _SearchTimeout


# Common spellings used in code.
ODRMStar = ODrMStar
ODrMstar = ODrMStar


__all__ = [
    "JointConfig",
    "JointPath",
    "MetaAgent",
    "ODRMStar",
    "ODrMStar",
    "ODrMstar",
    "Solution",
    "Vertex",
]
