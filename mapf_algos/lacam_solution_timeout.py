from __future__ import annotations

"""
MIT-licensed adapter of Keisuke Okumura's official Python LaCAM* + PIBT code.

Upstream source:
    https://github.com/Kei18/pylacam/tree/pibt

The core control flow follows the upstream ``pibt`` branch:

* a deque of high-level configurations;
* one lazy low-level constraint tree per high-level configuration;
* vanilla PIBT to complete partially constrained joint moves;
* optional LaCAM* graph rewiring / Dijkstra-style cost propagation;
* termination after the first solution when ``algorithm='lacam'``.

Adapter changes:

* generic adjacency-list graphs and arbitrary hashable vertices;
* the project constructor/solve interface;
* one monotonic wall-clock deadline shared by every operation;
* detailed benchmark statistics;
* deterministic random seeds;
* conventional LaCAM sum-of-loss used internally by the search;
* permanent-arrival SOC reported as ``final_cost``;
* native sum-of-loss retained as ``sum_of_loss_cost``.

Copyright (c) 2024 Keisuke Okumura

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from collections import deque
from dataclasses import dataclass, field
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

import random
import time


Vertex = Hashable
MetaAgent = FrozenSet[int]
JointConfig = Tuple[Vertex, ...]
JointPath = List[JointConfig]
Solution = Dict[MetaAgent, JointPath]

_INF = 10**18
_NIL = object()


class _SearchTimeout(RuntimeError):
    """Internal exception used to propagate the shared wall-clock timeout."""


@dataclass
class _LowLevelNode:
    """One node in LaCAM's lazy constraint-addition tree."""

    who: Tuple[int, ...] = tuple()
    where: Tuple[Vertex, ...] = tuple()
    depth: int = 0

    def get_child(self, who: int, where: Vertex) -> "_LowLevelNode":
        return _LowLevelNode(
            who=self.who + (who,),
            where=self.where + (where,),
            depth=self.depth + 1,
        )


@dataclass(eq=False)
class _HighLevelNode:
    """A high-level LaCAM configuration node."""

    Q: JointConfig
    order: Tuple[int, ...]
    parent: Optional["_HighLevelNode"] = None
    tree: Deque[_LowLevelNode] = field(
        default_factory=lambda: deque((_LowLevelNode(),))
    )
    g: int = 0
    h: int = 0
    f: int = field(init=False)
    neighbors: Set["_HighLevelNode"] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.f = self.g + self.h

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _HighLevelNode) and self.Q == other.Q

    def __hash__(self) -> int:
        return hash(self.Q)


class _DistanceTable:
    """Lazy reverse-BFS distance table, matching the upstream implementation."""

    def __init__(
        self,
        reverse_graph: Dict[Vertex, Tuple[Vertex, ...]],
        goal: Vertex,
        check_deadline,
        stats: Dict[str, object],
    ) -> None:
        self.reverse_graph = reverse_graph
        self.goal = goal
        self._check_deadline = check_deadline
        self._stats = stats
        self._queue: Deque[Vertex] = deque((goal,))
        self._dist: Dict[Vertex, int] = {goal: 0}
        self._fully_expanded = False

    def get(self, target: Vertex) -> int:
        self._stats["distance_queries"] = int(self._stats["distance_queries"]) + 1

        known = self._dist.get(target)
        if known is not None:
            self._stats["distance_cache_hits"] = (
                int(self._stats["distance_cache_hits"]) + 1
            )
            return known

        if self._fully_expanded:
            return _INF

        while self._queue:
            self._check_deadline()
            u = self._queue.popleft()
            d = self._dist[u]
            self._stats["distance_bfs_expansions"] = (
                int(self._stats["distance_bfs_expansions"]) + 1
            )

            for predecessor in self.reverse_graph.get(u, tuple()):
                if predecessor in self._dist:
                    continue
                self._dist[predecessor] = d + 1
                self._queue.append(predecessor)

            if u == target:
                return d

        self._fully_expanded = True
        return _INF


class _PIBT:
    """Vanilla PIBT adapted from the official ``pylacam`` PIBT branch."""

    def __init__(
        self,
        graph: Dict[Vertex, Tuple[Vertex, ...]],
        dist_tables: Sequence[_DistanceTable],
        seed: int,
        check_deadline,
        stats: Dict[str, object],
    ) -> None:
        self.N = len(dist_tables)
        if self.N <= 0:
            raise ValueError("PIBT requires at least one agent")

        self.graph = graph
        self.dist_tables = dist_tables
        self.rng = random.Random(seed)
        self._check_deadline = check_deadline
        self._stats = stats

        self.occupied_now: Dict[Vertex, int] = {}
        self.occupied_next: Dict[Vertex, int] = {}

    def _func_pibt(
        self,
        q_from: JointConfig,
        q_to: List[object],
        agent: int,
    ) -> bool:
        self._check_deadline()
        self._stats["pibt_recursive_calls"] = (
            int(self._stats["pibt_recursive_calls"]) + 1
        )

        candidates = [q_from[agent], *self.graph[q_from[agent]]]
        self.rng.shuffle(candidates)
        candidates.sort(key=lambda v: self.dist_tables[agent].get(v))

        for vertex in candidates:
            self._check_deadline()
            self._stats["pibt_candidate_evaluations"] = (
                int(self._stats["pibt_candidate_evaluations"]) + 1
            )

            # Vertex conflict.
            if vertex in self.occupied_next:
                self._stats["pibt_vertex_rejections"] = (
                    int(self._stats["pibt_vertex_rejections"]) + 1
                )
                continue

            occupying_agent = self.occupied_now.get(vertex)

            # Edge-swap conflict.
            if (
                occupying_agent is not None
                and q_to[occupying_agent] == q_from[agent]
            ):
                self._stats["pibt_edge_rejections"] = (
                    int(self._stats["pibt_edge_rejections"]) + 1
                )
                continue

            q_to[agent] = vertex
            self.occupied_next[vertex] = agent
            self._stats["pibt_vertex_assignments"] = (
                int(self._stats["pibt_vertex_assignments"]) + 1
            )

            # Priority inheritance. As in the upstream implementation, when
            # the inherited agent cannot move, it reserves its current vertex,
            # overwriting this tentative reservation before control returns.
            if (
                occupying_agent is not None
                and q_to[occupying_agent] is _NIL
            ):
                self._stats["pibt_priority_inheritances"] = (
                    int(self._stats["pibt_priority_inheritances"]) + 1
                )
                if not self._func_pibt(q_from, q_to, occupying_agent):
                    continue

            return True

        # Failed to secure a candidate: reserve the current location.
        q_to[agent] = q_from[agent]
        self.occupied_next[q_from[agent]] = agent
        self._stats["pibt_backtracks"] = int(self._stats["pibt_backtracks"]) + 1
        return False

    def step(
        self,
        q_from: JointConfig,
        q_to: List[object],
        order: Sequence[int],
    ) -> bool:
        self._check_deadline()
        self._stats["pibt_step_calls"] = int(self._stats["pibt_step_calls"]) + 1

        success = True
        self.occupied_now.clear()
        self.occupied_next.clear()

        # Register current locations first. This two-pass form is equivalent
        # to the grid-array initialization in the official implementation and
        # also works for arbitrary hashable vertices.
        for i, vertex in enumerate(q_from):
            self.occupied_now[vertex] = i

        # Validate and reserve any locations fixed by the low-level constraint
        # node before invoking PIBT for the remaining agents.
        for i, (source, target) in enumerate(zip(q_from, q_to)):
            self._check_deadline()
            if target is _NIL:
                continue

            assert target is not _NIL
            target_vertex = target  # type: ignore[assignment]

            if target_vertex in self.occupied_next:
                self._stats["pibt_fixed_vertex_conflicts"] = (
                    int(self._stats["pibt_fixed_vertex_conflicts"]) + 1
                )
                success = False
                break

            occupying_agent = self.occupied_now.get(target_vertex)
            if (
                occupying_agent is not None
                and occupying_agent != i
                and q_to[occupying_agent] == source
            ):
                self._stats["pibt_fixed_edge_conflicts"] = (
                    int(self._stats["pibt_fixed_edge_conflicts"]) + 1
                )
                success = False
                break

            self.occupied_next[target_vertex] = i

        if success:
            for agent in order:
                self._check_deadline()
                if q_to[agent] is _NIL:
                    if not self._func_pibt(q_from, q_to, agent):
                        success = False
                        break

        if not success:
            self._stats["pibt_step_failures"] = (
                int(self._stats["pibt_step_failures"]) + 1
            )

        self.occupied_now.clear()
        self.occupied_next.clear()
        return success


class LaCAM:
    """Official-Python-style LaCAM / LaCAM* with vanilla PIBT.

    Parameters
    ----------
    graph:
        Adjacency list. Waiting is added automatically.
    starts, goals:
        Dictionaries with identical integer agent IDs.
    algorithm:
        ``"lacam"`` stops at the first solution. ``"lacam_star"`` keeps the
        official graph-rewiring refinement active until optimality, OPEN
        exhaustion, or timeout.
    objective:
        SOC aliases are accepted for interface compatibility. The search uses
        LaCAM's native sum-of-loss objective, while ``final_cost`` reports the
        permanent-arrival SOC of the returned solution.
    max_runtime_sec:
        Optional shared monotonic wall-clock limit.
    seed:
        Seed for LaCAM's lazy-tree and priority-order tie breaking.
    pibt_seed:
        PIBT tie-breaking seed. The upstream branch constructs PIBT without
        passing LaCAM's seed, so ``None`` deliberately means 0 for fidelity.
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        algorithm: str = "lacam_star",
        objective: str = "SOC",
        max_runtime_sec: Optional[float] = None,
        seed: int = 0,
        *,
        pibt_seed: Optional[int] = None,
    ) -> None:
        self.algorithm = self._normalize_algorithm(algorithm)
        self.objective = self._normalize_objective(objective)
        self.max_runtime_sec = max_runtime_sec
        self.seed = int(seed)
        self.pibt_seed = 0 if pibt_seed is None else int(pibt_seed)

        if max_runtime_sec is not None and max_runtime_sec <= 0:
            raise ValueError("max_runtime_sec must be positive or None")

        if set(starts) != set(goals):
            raise ValueError("starts and goals must contain the same agent IDs")

        self.starts_by_id = dict(starts)
        self.goals_by_id = dict(goals)
        self.agents: Tuple[int, ...] = tuple(sorted(starts))
        self.num_agents = len(self.agents)

        if len(set(self.starts_by_id.values())) != self.num_agents:
            raise ValueError("Agent starts must be distinct")
        if len(set(self.goals_by_id.values())) != self.num_agents:
            raise ValueError("Agent goals must be distinct")

        vertices: Set[Vertex] = set(graph)
        for neighbors in graph.values():
            vertices.update(neighbors)
        vertices.update(self.starts_by_id.values())
        vertices.update(self.goals_by_id.values())

        self.graph: Dict[Vertex, Tuple[Vertex, ...]] = {}
        for vertex in vertices:
            seen: Set[Vertex] = set()
            normalized: List[Vertex] = []
            for neighbor in graph.get(vertex, []):
                if neighbor == vertex or neighbor in seen:
                    continue
                seen.add(neighbor)
                normalized.append(neighbor)
            self.graph[vertex] = tuple(normalized)

        self.reverse_graph: Dict[Vertex, Tuple[Vertex, ...]] = self._build_reverse_graph()
        self.start_config: JointConfig = tuple(
            self.starts_by_id[a] for a in self.agents
        )
        self.goal_config: JointConfig = tuple(
            self.goals_by_id[a] for a in self.agents
        )

        self._deadline: Optional[float] = None
        self._rng = random.Random(self.seed)
        self._stats: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self, verbose: bool = False) -> Tuple[Optional[Solution], Dict[str, object]]:
        started = time.perf_counter()
        self._deadline = (
            started + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )
        self._rng = random.Random(self.seed)
        self._stats = self._new_stats()
        log: List[str] = self._stats["log"]  # type: ignore[assignment]

        if self.num_agents == 0:
            self._stats.update(
                status="solution",
                optimal=True,
                timed_out=False,
                final_cost=0,
                sum_of_loss_cost=0,
                permanent_arrival_soc=0,
                costs_agree=True,
                generated=1,
                explored=1,
                generated_high_level_nodes=1,
                elapsed_sec=time.perf_counter() - started,
            )
            return {}, self._stats

        goal_node: Optional[_HighLevelNode] = None

        try:
            dist_tables = [
                _DistanceTable(
                    self.reverse_graph,
                    goal,
                    self._check_deadline,
                    self._stats,
                )
                for goal in self.goal_config
            ]

            # Safe early individual-reachability test.
            for i, start in enumerate(self.start_config):
                if dist_tables[i].get(start) >= _INF:
                    self._finish_stats(started, status="no_solution", optimal=True)
                    self._stats["termination_reason"] = "individual_goal_unreachable"
                    return None, self._stats

            pibt = _PIBT(
                graph=self.graph,
                dist_tables=dist_tables,
                seed=self.pibt_seed,
                check_deadline=self._check_deadline,
                stats=self._stats,
            )

            def heuristic(config: JointConfig) -> int:
                total = 0
                for i, vertex in enumerate(config):
                    distance = dist_tables[i].get(vertex)
                    if distance >= _INF:
                        return _INF
                    total += distance
                return total

            def get_order(config: JointConfig) -> Tuple[int, ...]:
                # Upstream: randomize first, then stable sort by descending
                # distance. This randomizes ties only.
                order = list(range(self.num_agents))
                self._rng.shuffle(order)
                order.sort(
                    key=lambda i: dist_tables[i].get(config[i]),
                    reverse=True,
                )
                return tuple(order)

            flg_star = self.algorithm == "lacam_star"
            open_nodes: Deque[_HighLevelNode] = deque()
            explored: Dict[JointConfig, _HighLevelNode] = {}
            initial = _HighLevelNode(
                Q=self.start_config,
                order=get_order(self.start_config),
                h=heuristic(self.start_config),
            )
            open_nodes.appendleft(initial)
            explored[initial.Q] = initial
            self._stats["generated_high_level_nodes"] = 1
            self._stats["generated"] = 1
            self._stats["explored"] = 1
            self._stats["open_pushes"] = 1
            self._stats["max_open_size"] = 1

            while open_nodes:
                self._check_deadline()
                self._stats["high_level_iterations"] = (
                    int(self._stats["high_level_iterations"]) + 1
                )
                node = open_nodes[0]

                if goal_node is None and node.Q == self.goal_config:
                    goal_node = node
                    self._stats["solutions_found"] = (
                        int(self._stats["solutions_found"]) + 1
                    )
                    self._stats["initial_solution_cost"] = node.g
                    if verbose:
                        log.append(f"initial solution found: cost={node.g}")

                    if not flg_star:
                        break

                # LaCAM* lower-bound pruning from the official source.
                if goal_node is not None and goal_node.g <= node.f:
                    open_nodes.popleft()
                    self._stats["lower_bound_prunes"] = (
                        int(self._stats["lower_bound_prunes"]) + 1
                    )
                    continue

                if not node.tree:
                    open_nodes.popleft()
                    self._stats["exhausted_low_level_trees"] = (
                        int(self._stats["exhausted_low_level_trees"]) + 1
                    )
                    continue

                low_node = node.tree.popleft()
                self._stats["low_level_expansions"] = (
                    int(self._stats["low_level_expansions"]) + 1
                )

                if low_node.depth < self.num_agents:
                    constrained_agent = node.order[low_node.depth]
                    current = node.Q[constrained_agent]
                    candidates = [current, *self.graph[current]]
                    self._rng.shuffle(candidates)
                    for target in candidates:
                        node.tree.append(
                            low_node.get_child(constrained_agent, target)
                        )
                    self._stats["low_level_nodes_generated"] = (
                        int(self._stats["low_level_nodes_generated"])
                        + len(candidates)
                    )

                generator_started = time.perf_counter()
                self._stats["generator_calls"] = (
                    int(self._stats["generator_calls"]) + 1
                )
                q_to = self._configuration_generator(
                    node=node,
                    low_node=low_node,
                    pibt=pibt,
                )
                self._stats["low_level_time_sec"] = (
                    float(self._stats["low_level_time_sec"])
                    + time.perf_counter()
                    - generator_started
                )

                if q_to is None:
                    self._stats["invalid_generated_configurations"] = (
                        int(self._stats["invalid_generated_configurations"]) + 1
                    )
                    continue

                self._stats["valid_generated_configurations"] = (
                    int(self._stats["valid_generated_configurations"]) + 1
                )

                known = explored.get(q_to)
                if known is not None:
                    self._stats["known_configuration_hits"] = (
                        int(self._stats["known_configuration_hits"]) + 1
                    )
                    if known not in node.neighbors:
                        node.neighbors.add(known)
                        self._stats["neighbor_edges"] = (
                            int(self._stats["neighbor_edges"]) + 1
                        )

                    open_nodes.appendleft(known)
                    self._stats["open_pushes"] = int(self._stats["open_pushes"]) + 1
                    self._stats["known_node_reinsertions"] = (
                        int(self._stats["known_node_reinsertions"]) + 1
                    )
                    self._stats["max_open_size"] = max(
                        int(self._stats["max_open_size"]), len(open_nodes)
                    )

                    # Dijkstra-style graph rewrite from the official LaCAM*.
                    propagation: Deque[_HighLevelNode] = deque((node,))
                    while propagation and flg_star:
                        self._check_deadline()
                        from_node = propagation.popleft()
                        self._stats["rewrite_queue_pops"] = (
                            int(self._stats["rewrite_queue_pops"]) + 1
                        )

                        for to_node in from_node.neighbors:
                            self._check_deadline()
                            self._stats["rewrite_edge_relaxations"] = (
                                int(self._stats["rewrite_edge_relaxations"]) + 1
                            )
                            candidate_g = from_node.g + self.edge_cost(
                                from_node.Q, to_node.Q
                            )
                            if candidate_g >= to_node.g:
                                continue

                            old_goal_cost = goal_node.g if goal_node is to_node else None
                            to_node.g = candidate_g
                            to_node.f = to_node.g + to_node.h
                            to_node.parent = from_node
                            propagation.append(to_node)
                            self._stats["rewrites"] = int(self._stats["rewrites"]) + 1

                            if goal_node is to_node:
                                self._stats["incumbent_updates"] = (
                                    int(self._stats["incumbent_updates"]) + 1
                                )
                                if verbose:
                                    log.append(
                                        f"solution cost update: {old_goal_cost} -> {candidate_g}"
                                    )

                            if goal_node is not None and to_node.f < goal_node.g:
                                open_nodes.appendleft(to_node)
                                self._stats["open_pushes"] = (
                                    int(self._stats["open_pushes"]) + 1
                                )
                                self._stats["rewrite_reinsertions"] = (
                                    int(self._stats["rewrite_reinsertions"]) + 1
                                )
                                self._stats["max_open_size"] = max(
                                    int(self._stats["max_open_size"]), len(open_nodes)
                                )
                else:
                    new_node = _HighLevelNode(
                        Q=q_to,
                        parent=node,
                        order=get_order(q_to),
                        g=node.g + self.edge_cost(node.Q, q_to),
                        h=heuristic(q_to),
                    )
                    node.neighbors.add(new_node)
                    self._stats["neighbor_edges"] = int(self._stats["neighbor_edges"]) + 1
                    open_nodes.appendleft(new_node)
                    explored[q_to] = new_node
                    self._stats["generated_high_level_nodes"] = (
                        int(self._stats["generated_high_level_nodes"]) + 1
                    )
                    self._stats["generated"] = int(self._stats["generated"]) + 1
                    self._stats["explored"] = int(self._stats["explored"]) + 1
                    self._stats["open_pushes"] = int(self._stats["open_pushes"]) + 1
                    self._stats["max_open_size"] = max(
                        int(self._stats["max_open_size"]), len(open_nodes)
                    )

            path = self._backtrack(goal_node)

            if goal_node is None:
                # If the loop ended naturally, the finite search graph was
                # exhausted and infeasibility is certified.
                self._finish_stats(started, status="no_solution", optimal=True)
                self._stats["termination_reason"] = "open_exhausted"
                return None, self._stats

            sum_of_loss_cost = self.path_cost(path)
            soc_cost = self.permanent_arrival_soc(path)

            # LaCAM/LaCAM* still search under their native sum-of-loss
            # objective. For cross-algorithm evaluation, report the
            # permanent-arrival SOC of the returned solution as final_cost.
            self._stats["final_cost"] = soc_cost
            self._stats["sum_of_loss_cost"] = sum_of_loss_cost
            self._stats["permanent_arrival_soc"] = soc_cost
            self._stats["costs_agree"] = sum_of_loss_cost == soc_cost

            if verbose:
                log.append(
                    f"solved with sum-of-loss={sum_of_loss_cost}; "
                    f"reported SOC={soc_cost}"
                )

            if flg_star:
                # Natural OPEN exhaustion proves optimality for the cumulative
                # transition cost used by this implementation.
                optimal = not open_nodes
                reason = "open_exhausted" if optimal else "first_solution"
            else:
                optimal = False
                reason = "first_solution"

            self._finish_stats(started, status="solution", optimal=optimal)
            self._stats["termination_reason"] = reason
            return self._pack_solution(path), self._stats

        except _SearchTimeout:
            self._stats["timed_out"] = True
            self._stats["optimal"] = False
            self._stats["elapsed_sec"] = time.perf_counter() - started
            self._stats["total_expansions"] = (
                int(self._stats["high_level_iterations"])
                + int(self._stats["low_level_expansions"])
            )
            if self._deadline is not None:
                self._stats["timeout_overrun_sec"] = max(
                    0.0, time.perf_counter() - self._deadline
                )

            # The official implementation returns the current incumbent even
            # when refinement ends because of the time limit. Preserve that
            # behavior instead of discarding an already found solution.
            if goal_node is not None:
                path = self._backtrack(goal_node)
                sum_of_loss_cost = self.path_cost(path)
                soc_cost = self.permanent_arrival_soc(path)
                # Distinguish a completed optimal/first-solution return from
                # an incumbent returned because the time limit expired.
                #self._stats["status"] = "solution_timeout"
                self._stats["status"] = "solution_t"
                self._stats["termination_reason"] = "timeout_with_incumbent"
                self._stats["final_cost"] = soc_cost
                self._stats["sum_of_loss_cost"] = sum_of_loss_cost
                self._stats["permanent_arrival_soc"] = soc_cost
                self._stats["costs_agree"] = sum_of_loss_cost == soc_cost

                if verbose:
                    log.append(
                        f"timeout incumbent: sum-of-loss={sum_of_loss_cost}; "
                        f"reported SOC={soc_cost}"
                    )

                return self._pack_solution(path), self._stats

            self._stats["status"] = "timeout"
            self._stats["termination_reason"] = "timeout_without_incumbent"
            return None, self._stats
        finally:
            self._deadline = None

    # ------------------------------------------------------------------
    # Official algorithm helpers
    # ------------------------------------------------------------------

    def _configuration_generator(
        self,
        node: _HighLevelNode,
        low_node: _LowLevelNode,
        pibt: _PIBT,
    ) -> Optional[JointConfig]:
        self._check_deadline()
        q_to: List[object] = [_NIL for _ in range(self.num_agents)]

        for k in range(low_node.depth):
            q_to[low_node.who[k]] = low_node.where[k]

        if not pibt.step(node.Q, q_to, node.order):
            return None

        if any(vertex is _NIL for vertex in q_to):
            raise RuntimeError("PIBT reported success with an incomplete configuration")

        return tuple(q_to)  # type: ignore[arg-type]

    @staticmethod
    def _backtrack(goal_node: Optional[_HighLevelNode]) -> JointPath:
        path: JointPath = []
        node = goal_node
        seen: Set[JointConfig] = set()

        while node is not None:
            if node.Q in seen:
                raise RuntimeError("A parent cycle was created in LaCAM*")
            seen.add(node.Q)
            path.append(node.Q)
            node = node.parent

        path.reverse()
        return path

    def edge_cost(self, q_from: JointConfig, q_to: JointConfig) -> int:
        """Official sum-of-loss edge cost: goal self-waits cost zero."""
        return sum(
            0
            if self.goal_config[i] == q_from[i] == q_to[i]
            else 1
            for i in range(self.num_agents)
        )

    def path_cost(self, path: Sequence[JointConfig]) -> int:
        return sum(
            self.edge_cost(path[t], path[t + 1])
            for t in range(len(path) - 1)
        )

    def permanent_arrival_soc(self, path: Sequence[JointConfig]) -> int:
        """Compute permanent-arrival SOC for reporting and evaluation."""
        if not path:
            return 0

        total = 0
        final_time = len(path) - 1
        for i, goal in enumerate(self.goal_config):
            arrival = final_time
            while arrival > 0 and path[arrival - 1][i] == goal:
                arrival -= 1
            total += arrival
        return total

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

    def unpack_joint_path(self, solution: Solution) -> JointPath:
        if not solution:
            return [tuple()]
        if len(solution) != 1:
            raise ValueError("A LaCAM solution must contain one joint meta-agent")
        return next(iter(solution.values()))

    def individual_paths(self, solution: Solution) -> Dict[int, List[Vertex]]:
        path = self.unpack_joint_path(solution)
        return {
            agent: [config[i] for config in path]
            for i, agent in enumerate(self.agents)
        }

    # ------------------------------------------------------------------
    # Infrastructure and statistics
    # ------------------------------------------------------------------

    def _build_reverse_graph(self) -> Dict[Vertex, Tuple[Vertex, ...]]:
        reverse_lists: Dict[Vertex, List[Vertex]] = {
            vertex: [] for vertex in self.graph
        }
        for source, neighbors in self.graph.items():
            for target in neighbors:
                reverse_lists.setdefault(target, []).append(source)
        return {
            vertex: tuple(predecessors)
            for vertex, predecessors in reverse_lists.items()
        }

    def _check_deadline(self) -> None:
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            raise _SearchTimeout

    def _pack_solution(self, path: JointPath) -> Solution:
        return {frozenset(self.agents): path}

    def _finish_stats(self, started: float, status: str, optimal: bool) -> None:
        self._stats["status"] = status
        self._stats["optimal"] = optimal
        self._stats["timed_out"] = False
        self._stats["elapsed_sec"] = time.perf_counter() - started
        self._stats["total_expansions"] = (
            int(self._stats["high_level_iterations"])
            + int(self._stats["low_level_expansions"])
        )

    def _new_stats(self) -> Dict[str, object]:
        return {
            "status": "running",
            "algorithm": self.algorithm,
            "implementation": "official_pylacam_pibt_adapter",
            "objective": self.objective,
            "search_objective": "sum_of_loss",
            "reported_cost_objective": "SOC",
            "optimal_for": "sum_of_loss",
            "optimal": False,
            "timed_out": False,
            "termination_reason": None,
            "elapsed_sec": 0.0,
            "timeout_overrun_sec": 0.0,
            "final_cost": None,
            "sum_of_loss_cost": None,
            "permanent_arrival_soc": None,
            "costs_agree": None,
            "initial_solution_cost": None,
            # Existing benchmark-compatible fields.
            "high_level_iterations": 0,
            "low_level_expansions": 0,
            "low_level_time_sec": 0.0,
            "generated": 0,
            "explored": 0,
            "rewrites": 0,
            "generator_calls": 0,
            "total_expansions": 0,
            # High-level graph/search details.
            "generated_high_level_nodes": 0,
            "known_configuration_hits": 0,
            "known_node_reinsertions": 0,
            "neighbor_edges": 0,
            "open_pushes": 0,
            "max_open_size": 0,
            "solutions_found": 0,
            "incumbent_updates": 0,
            "lower_bound_prunes": 0,
            "exhausted_low_level_trees": 0,
            "rewrite_queue_pops": 0,
            "rewrite_edge_relaxations": 0,
            "rewrite_reinsertions": 0,
            # Lazy constraint tree and configuration generation.
            "low_level_nodes_generated": 0,
            "valid_generated_configurations": 0,
            "invalid_generated_configurations": 0,
            # PIBT details.
            "pibt_step_calls": 0,
            "pibt_step_failures": 0,
            "pibt_recursive_calls": 0,
            "pibt_candidate_evaluations": 0,
            "pibt_vertex_assignments": 0,
            "pibt_priority_inheritances": 0,
            "pibt_backtracks": 0,
            "pibt_vertex_rejections": 0,
            "pibt_edge_rejections": 0,
            "pibt_fixed_vertex_conflicts": 0,
            "pibt_fixed_edge_conflicts": 0,
            # Lazy distance-table details.
            "distance_queries": 0,
            "distance_cache_hits": 0,
            "distance_bfs_expansions": 0,
            "log": [],
        }

    @staticmethod
    def _normalize_algorithm(value: str) -> str:
        key = value.strip().lower().replace("-", "_").replace("*", "_star")
        key = key.replace("__", "_")
        if key in {"lacam", "la_cam"}:
            return "lacam"
        if key in {"lacam_star", "la_cam_star", "lacamstar"}:
            return "lacam_star"
        raise ValueError("algorithm must be 'lacam' or 'lacam_star'")

    @staticmethod
    def _normalize_objective(value: str) -> str:
        key = value.strip().lower().replace("-", "_").replace(" ", "_")
        if key in {"soc", "sum_of_costs", "sum_of_loss", "sol", "loss"}:
            return "sum_of_loss"
        raise ValueError(
            "The official Python PIBT branch supports only SOC/sum_of_loss"
        )


# Common aliases used in code.
LaCAMStar = LaCAM


__all__ = [
    "JointConfig",
    "JointPath",
    "LaCAM",
    "LaCAMStar",
    "MetaAgent",
    "Solution",
    "Vertex",
]
