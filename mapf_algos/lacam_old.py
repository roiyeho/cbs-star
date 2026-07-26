from __future__ import annotations

"""LaCAM and LaCAM* for multi-agent path finding (MAPF).

The implementation follows Algorithms 1, 3, 4, and 5 in:

    Keisuke Okumura, "Improving LaCAM for Scalable Eventually Optimal
    Multi-Agent Pathfinding", IJCAI 2023.

It intentionally uses the same graph / starts / goals conventions as the
``CBSStar`` class in ``cbs_star.py``.  ``solve()`` also returns a
``(solution, stats)`` pair.  The solution is represented as a single
meta-agent containing all agents, so its type is compatible with the
``Pi`` dictionary returned by CBSStar::

    {frozenset(all_agent_ids): [joint_config_0, joint_config_1, ...]}

A joint configuration is ordered by sorted agent id.

Notes
-----
* ``objective="SOC"`` is kept for compatibility with Complete-CBS.  As in
  the supplied Complete-CBS code and the LaCAM* paper, the implemented
  accumulated transition cost is technically *sum-of-loss*, not the
  history-dependent flowtime definition sometimes called sum-of-costs.
* The paper's improved PIBT swap detector assumes an undirected graph.
* LaCAM* is eventually optimal only when allowed to exhaust OPEN.  If a
  runtime limit interrupts it after finding an incumbent, that incumbent is
  returned with ``stats["optimal"] == False``.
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

import heapq
import itertools
import math
import random
import time


Vertex = Hashable
MetaAgent = FrozenSet[int]
JointConfig = Tuple[Vertex, ...]
JointPath = List[JointConfig]
Solution = Dict[MetaAgent, JointPath]

_INF = 10**18


class _SearchTimeout(RuntimeError):
    """Internal exception used to interrupt long generator/repair calls."""


@dataclass(frozen=True, slots=True)
class _LowLevelNode:
    """A node in LaCAM's lazy constraint tree.

    The path from this node to the root specifies a partial next
    configuration: ``who`` must be at ``where`` in the next configuration.
    """

    parent: Optional["_LowLevelNode"] = None
    who: Optional[int] = None  # internal agent index
    where: Optional[Vertex] = None
    depth: int = 0

    @classmethod
    def child(cls, parent: "_LowLevelNode", who: int, where: Vertex) -> "_LowLevelNode":
        return cls(parent=parent, who=who, where=where, depth=parent.depth + 1)

    def assignments(self) -> List[Tuple[int, Vertex]]:
        result: List[Tuple[int, Vertex]] = []
        node: Optional[_LowLevelNode] = self
        while node is not None and node.parent is not None:
            assert node.who is not None
            result.append((node.who, node.where))
            node = node.parent
        result.reverse()
        return result


@dataclass(slots=True)
class _HighLevelNode:
    config: JointConfig
    parent: Optional["_HighLevelNode"]
    g: int
    h: int
    priorities: Tuple[float, ...]
    order: Tuple[int, ...]
    node_id: int
    neighbors: Set[JointConfig] = field(default_factory=set)
    search_tree: Deque[_LowLevelNode] = field(
        default_factory=lambda: deque([_LowLevelNode()])
    )

    @property
    def f(self) -> int:
        return self.g + self.h


class LaCAM:
    """Run either LaCAM or LaCAM* by changing ``algorithm``.

    Parameters
    ----------
    graph:
        Adjacency list.  Waiting is added automatically, so self-loops are
        unnecessary.
    starts, goals:
        Maps from arbitrary integer agent ids to vertices.  Joint
        configurations use sorted agent-id order.
    algorithm:
        ``"lacam"`` or ``"lacam_star"`` (``"lacam*"`` is also accepted).
    objective:
        ``"SOC"`` / ``"sum_of_loss"`` or ``"makespan"``.
    max_runtime_sec:
        Optional wall-clock limit.  LaCAM* returns its best incumbent if one
        exists when the limit is reached.
    use_swap:
        Whether to use the improved PIBT swap detector from Algorithm 4.
        If omitted, the default is ``False`` for original LaCAM and ``True``
        for LaCAM*.
    seed:
        Seed for randomized low-level child ordering, PIBT tie-breaking, and
        LaCAM* restarts.  Set to ``None`` for deterministic stable ordering
        and to disable random restarts.
    restart_rate:
        Probability of reinserting the start node rather than an already
        explored successor in LaCAM*.  The paper suggests a small value such
        as 0.1% (0.001).
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        algorithm: str = "lacam_star",
        objective: str = "SOC",
        max_runtime_sec: Optional[float] = None,
        use_swap: Optional[bool] = None,
        seed: Optional[int] = 0,
        restart_rate: float = 0.001,
    ) -> None:
        self.algorithm = self._normalize_algorithm(algorithm)
        self.objective = self._normalize_objective(objective)
        self.max_runtime_sec = max_runtime_sec
        self.use_swap = (self.algorithm == "lacam_star") if use_swap is None else use_swap
        self.seed = seed
        self.restart_rate = restart_rate

        if max_runtime_sec is not None and max_runtime_sec < 0:
            raise ValueError("max_runtime_sec must be nonnegative or None")
        if not 0.0 <= restart_rate <= 1.0:
            raise ValueError("restart_rate must be in [0, 1]")

        self.starts = dict(starts)
        self.goals = dict(goals)
        if set(self.starts) != set(self.goals):
            raise ValueError("starts and goals must contain exactly the same agent ids")

        self.agents: Tuple[int, ...] = tuple(sorted(self.starts))
        self._index_of_agent = {agent: i for i, agent in enumerate(self.agents)}
        self.num_agents = len(self.agents)

        if len(set(self.starts.values())) != len(self.starts):
            raise ValueError("MAPF requires distinct start vertices")
        if len(set(self.goals.values())) != len(self.goals):
            raise ValueError("This implementation assumes distinct goal vertices")

        # Normalize the adjacency list while preserving user-provided order.
        vertices: Set[Vertex] = set(graph)
        for nbrs in graph.values():
            vertices.update(nbrs)
        vertices.update(self.starts.values())
        vertices.update(self.goals.values())

        self.graph: Dict[Vertex, List[Vertex]] = {}
        for v in vertices:
            seen: Set[Vertex] = set()
            nbrs: List[Vertex] = []
            for u in graph.get(v, []):
                if u == v or u in seen:
                    continue
                seen.add(u)
                nbrs.append(u)
            self.graph[v] = nbrs

        if self.use_swap and not self._is_undirected():
            raise ValueError(
                "The improved PIBT swap detector assumes an undirected graph. "
                "Use use_swap=False for a directed graph."
            )

        self.start_config: JointConfig = tuple(self.starts[a] for a in self.agents)
        self.goal_config: JointConfig = tuple(self.goals[a] for a in self.agents)

        self.reverse_graph = self._build_reverse_graph()
        self.dist_to_goal: List[Dict[Vertex, int]] = [
            self._compute_distances_to_goal(self.goal_config[i])
            for i in range(self.num_agents)
        ]

        self._rng = random.Random(seed) if seed is not None else None
        self._deadline: Optional[float] = None
        self._node_counter = itertools.count()

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def solve(self, verbose: bool = False) -> Tuple[Optional[Solution], Dict[str, object]]:
        """Solve the MAPF instance.

        Returns
        -------
        solution, stats:
            ``solution`` is ``None`` if no incumbent exists.  Otherwise it is
            a Complete-CBS-compatible ``Pi`` dictionary containing one joint
            meta-agent.  See the module docstring for the exact format.
        """

        start_time = time.perf_counter()
        self._deadline = (
            start_time + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )

        # Re-seed for reproducibility if the same solver object is run twice.
        self._rng = random.Random(self.seed) if self.seed is not None else None
        self._node_counter = itertools.count()

        stats: Dict[str, object] = {
            "status": "running",
            "algorithm": self.algorithm,
            "objective": self.objective,
            "optimal": False,
            "timed_out": False,
            "high_level_iterations": 0,
            "generated": 0,
            "explored": 0,
            "open_pushes": 0,
            "low_level_expansions": 0,
            "constraint_nodes_generated": 0,
            "generator_calls": 0,
            "generator_failures": 0,
            "known_successors": 0,
            "rewrites": 0,
            "relaxation_updates": 0,
            "first_solution_cost": None,
            "first_solution_time_sec": None,
            "final_cost": None,
            "incumbent_history": [],
            "elapsed_sec": 0.0,
            "log": [],
        }
        log: List[str] = stats["log"]  # type: ignore[assignment]
        history: List[Dict[str, object]] = stats["incumbent_history"]  # type: ignore[assignment]

        if self.num_agents == 0:
            stats.update(
                status="solution",
                optimal=True,
                generated=1,
                explored=1,
                first_solution_cost=0,
                first_solution_time_sec=0.0,
                final_cost=0,
                elapsed_sec=time.perf_counter() - start_time,
            )
            return {}, stats

        # A disconnected single-agent problem makes the MAPF instance
        # immediately impossible.
        if any(
            self.start_config[i] not in self.dist_to_goal[i]
            for i in range(self.num_agents)
        ):
            stats.update(
                status="no_solution",
                optimal=True,
                elapsed_sec=time.perf_counter() - start_time,
            )
            return None, stats

        explored: Dict[JointConfig, _HighLevelNode] = {}
        open_stack: List[_HighLevelNode] = []

        root = self._make_high_level_node(
            config=self.start_config,
            parent=None,
            g=0,
        )
        explored[root.config] = root
        open_stack.append(root)
        stats["generated"] = 1
        stats["explored"] = 1
        stats["open_pushes"] = 1

        goal_node: Optional[_HighLevelNode] = None
        timed_out = False

        try:
            while open_stack:
                self._check_deadline()
                stats["high_level_iterations"] = int(stats["high_level_iterations"]) + 1

                # DFS high-level search: do not pop until the node's lazy
                # successor tree is exhausted or the node is pruned.
                node = open_stack[-1]

                if verbose:
                    log.append(
                        f"iteration={stats['high_level_iterations']} "
                        f"node={node.node_id} g={node.g} h={node.h} "
                        f"f={node.f} tree={len(node.search_tree)}"
                    )

                if not node.search_tree:
                    open_stack.pop()
                    continue

                # LaCAM* branch-and-bound pruning (Algorithm 3, line 7).
                if (
                    self.algorithm == "lacam_star"
                    and goal_node is not None
                    and node.f >= goal_node.f
                ):
                    open_stack.pop()
                    continue

                # Goal handling differs between LaCAM and LaCAM*.
                if node.config == self.goal_config:
                    if self.algorithm == "lacam":
                        path = self._backtrack(node)
                        cost = self.path_cost(path)
                        elapsed = time.perf_counter() - start_time
                        stats.update(
                            status="solution",
                            optimal=False,
                            first_solution_cost=cost,
                            first_solution_time_sec=elapsed,
                            final_cost=cost,
                            elapsed_sec=elapsed,
                        )
                        history.append({"time_sec": elapsed, "cost": cost})
                        return self._pack_solution(path), stats

                    if goal_node is None:
                        goal_node = node
                        elapsed = time.perf_counter() - start_time
                        stats["first_solution_cost"] = node.g
                        stats["first_solution_time_sec"] = elapsed
                        history.append({"time_sec": elapsed, "cost": node.g})
                        if verbose:
                            log.append(f"found incumbent cost={node.g}")
                    # Keep searching; the goal node can later receive a better
                    # parent/g-value through rewrite().
                    continue

                # Pop one low-level constraint node and lazily expand it.
                low = node.search_tree.popleft()
                stats["low_level_expansions"] = int(stats["low_level_expansions"]) + 1
                generated_constraints = self._expand_low_level_tree(node, low)
                stats["constraint_nodes_generated"] = (
                    int(stats["constraint_nodes_generated"]) + generated_constraints
                )

                stats["generator_calls"] = int(stats["generator_calls"]) + 1
                new_config = self._configuration_generator(node, low)
                if new_config is None:
                    stats["generator_failures"] = int(stats["generator_failures"]) + 1
                    continue

                known = explored.get(new_config)
                if known is not None:
                    stats["known_successors"] = int(stats["known_successors"]) + 1

                    if self.algorithm == "lacam":
                        continue

                    stats["rewrites"] = int(stats["rewrites"]) + 1
                    updates, goal_improvements = self._rewrite(
                        node,
                        known,
                        goal_node,
                        explored,
                        open_stack,
                    )
                    stats["relaxation_updates"] = (
                        int(stats["relaxation_updates"]) + updates
                    )
                    for improved_cost in goal_improvements:
                        elapsed = time.perf_counter() - start_time
                        history.append({"time_sec": elapsed, "cost": improved_cost})
                        if verbose:
                            log.append(f"improved incumbent cost={improved_cost}")

                    # Implementation tip from the paper: reinsert the known
                    # node, with a small chance of restarting from S.
                    insert_node = known
                    if self._rng is not None and self._rng.random() < self.restart_rate:
                        insert_node = root
                    if goal_node is None or insert_node.f < goal_node.f:
                        open_stack.append(insert_node)
                        stats["open_pushes"] = int(stats["open_pushes"]) + 1
                    continue

                new_g = node.g + self.edge_cost(node.config, new_config)
                child = self._make_high_level_node(
                    config=new_config,
                    parent=node,
                    g=new_g,
                )
                node.neighbors.add(new_config)
                explored[new_config] = child
                stats["generated"] = int(stats["generated"]) + 1
                stats["explored"] = len(explored)

                if (
                    self.algorithm == "lacam"
                    or goal_node is None
                    or child.f < goal_node.f
                ):
                    open_stack.append(child)
                    stats["open_pushes"] = int(stats["open_pushes"]) + 1

        except _SearchTimeout:
            timed_out = True

        elapsed = time.perf_counter() - start_time
        stats["elapsed_sec"] = elapsed
        stats["timed_out"] = timed_out
        stats["explored"] = len(explored)

        if goal_node is not None:
            path = self._backtrack(goal_node)
            stats["final_cost"] = goal_node.g
            if open_stack:
                stats["status"] = "solution_timeout" if timed_out else "solution_interrupted"
                stats["optimal"] = False
            else:
                stats["status"] = "solution"
                stats["optimal"] = True
            return self._pack_solution(path), stats

        if timed_out:
            stats["status"] = "timeout"
            return None, stats

        stats["status"] = "no_solution"
        # Exhaustion proves unsolvability for both variants.  LaCAM is
        # complete even though a found solution is not necessarily optimal.
        stats["optimal"] = True
        return None, stats

    def edge_cost(self, q_from: JointConfig, q_to: JointConfig) -> int:
        """Accumulated transition cost used by LaCAM*."""
        if self.objective == "makespan":
            return 1
        return sum(
            0
            if q_from[i] == self.goal_config[i] and q_to[i] == self.goal_config[i]
            else 1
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
        return sum(self.edge_cost(path[t], path[t + 1]) for t in range(len(path) - 1))

    def unpack_joint_path(self, solution: Solution) -> JointPath:
        """Extract LaCAM's joint path from the Complete-CBS-compatible result."""
        if not solution:
            return [tuple()]
        if len(solution) != 1:
            raise ValueError("A LaCAM solution must contain exactly one meta-agent")
        return next(iter(solution.values()))

    def individual_paths(self, solution: Solution) -> Dict[int, List[Vertex]]:
        path = self.unpack_joint_path(solution)
        return {
            agent: [config[i] for config in path]
            for i, agent in enumerate(self.agents)
        }

    def validate_joint_path(self, path: Sequence[JointConfig]) -> bool:
        if not path or tuple(path[0]) != self.start_config or tuple(path[-1]) != self.goal_config:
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
    # High-level search and lazy constraint tree
    # ------------------------------------------------------------------

    def _make_high_level_node(
        self,
        config: JointConfig,
        parent: Optional[_HighLevelNode],
        g: int,
    ) -> _HighLevelNode:
        if parent is None:
            denom = max(1, self.num_agents)
            priorities = tuple(
                self.dist_to_goal[i].get(config[i], _INF) / denom
                for i in range(self.num_agents)
            )
        else:
            values: List[float] = []
            for i in range(self.num_agents):
                previous = parent.priorities[i]
                if self.dist_to_goal[i].get(config[i], _INF) != 0:
                    values.append(previous + 1.0)
                else:
                    values.append(previous - math.floor(previous))
            priorities = tuple(values)

        order = tuple(
            sorted(
                range(self.num_agents),
                key=lambda i: priorities[i],
                reverse=True,
            )
        )

        return _HighLevelNode(
            config=config,
            parent=parent,
            g=g,
            h=self.heuristic(config),
            priorities=priorities,
            order=order,
            node_id=next(self._node_counter),
        )

    def _expand_low_level_tree(self, node: _HighLevelNode, low: _LowLevelNode) -> int:
        if low.depth >= self.num_agents:
            return 0

        agent_index = node.order[low.depth]
        current = node.config[agent_index]
        candidates = list(self.graph[current]) + [current]
        if self._rng is not None:
            self._rng.shuffle(candidates)

        for target in candidates:
            node.search_tree.append(_LowLevelNode.child(low, agent_index, target))
        return len(candidates)

    def _rewrite(
        self,
        from_node: _HighLevelNode,
        to_node: _HighLevelNode,
        goal_node: Optional[_HighLevelNode],
        explored: Dict[JointConfig, _HighLevelNode],
        open_stack: List[_HighLevelNode],
    ) -> Tuple[int, List[int]]:
        """Add a known arc and propagate better g-values (Algorithm 3)."""

        from_node.neighbors.add(to_node.config)

        counter = itertools.count()
        heap: List[Tuple[int, int, _HighLevelNode]] = [
            (from_node.g, next(counter), from_node)
        ]
        updates = 0
        goal_improvements: List[int] = []

        while heap:
            self._check_deadline()
            queued_g, _tie, current = heapq.heappop(heap)
            if queued_g != current.g:
                continue

            for next_config in current.neighbors:
                nxt = explored[next_config]
                candidate_g = current.g + self.edge_cost(current.config, nxt.config)
                if candidate_g >= nxt.g:
                    continue

                nxt.g = candidate_g
                nxt.parent = current
                updates += 1
                heapq.heappush(heap, (nxt.g, next(counter), nxt))

                if nxt is goal_node:
                    goal_improvements.append(nxt.g)

                # Revive promising nodes after their g-value decreases.
                if goal_node is not None and nxt.f < goal_node.f:
                    open_stack.append(nxt)

        return updates, goal_improvements

    # ------------------------------------------------------------------
    # Configuration generator: constrained PIBT (+ optional swap)
    # ------------------------------------------------------------------

    def _configuration_generator(
        self,
        node: _HighLevelNode,
        low: _LowLevelNode,
    ) -> Optional[JointConfig]:
        self._check_deadline()
        q_now = node.config
        q_next: List[Optional[Vertex]] = [None] * self.num_agents
        occupied_now: Dict[Vertex, int] = {v: i for i, v in enumerate(q_now)}
        occupied_next: Dict[Vertex, int] = {}

        # Apply the partial next-configuration constraints encoded by the
        # low-level tree path.
        for i, target in low.assignments():
            if target != q_now[i] and target not in self.graph[q_now[i]]:
                return None
            if target in occupied_next:
                return None

            # Edge-swap collision with an already constrained agent.
            for j, next_j in enumerate(q_next):
                if next_j is None or i == j:
                    continue
                if q_now[i] == next_j and q_now[j] == target:
                    return None

            q_next[i] = target
            occupied_next[target] = i

        for i in node.order:
            self._check_deadline()
            if q_next[i] is None and not self._pibt(
                i,
                q_now,
                q_next,
                occupied_now,
                occupied_next,
            ):
                return None

        if any(v is None for v in q_next):
            return None

        result = tuple(q_next)  # type: ignore[arg-type]
        if not self._is_connected_transition(q_now, result):
            return None
        return result

    def _pibt(
        self,
        i: int,
        q_now: JointConfig,
        q_next: List[Optional[Vertex]],
        occupied_now: Dict[Vertex, int],
        occupied_next: Dict[Vertex, int],
    ) -> bool:
        self._check_deadline()
        current = q_now[i]
        candidates = self._ordered_candidates(i, current)

        swap_agent: Optional[int] = None
        if self.use_swap:
            swap_agent = self._swap_possible_and_required(
                i,
                candidates,
                q_now,
                q_next,
                occupied_now,
            )
            if swap_agent is not None:
                candidates.reverse()

        for rank, target in enumerate(candidates):
            self._check_deadline()
            if target in occupied_next:
                continue

            occupant = occupied_now.get(target)

            # Avoid an edge swap with an already assigned occupant.
            if occupant is not None and q_next[occupant] == current:
                continue

            # Reserve target for i.
            q_next[i] = target
            occupied_next[target] = i

            # Priority inheritance: plan the displaced agent first.
            if (
                occupant is not None
                and occupant != i
                and q_next[occupant] is None
                and not self._pibt(
                    occupant,
                    q_now,
                    q_next,
                    occupied_now,
                    occupied_next,
                )
            ):
                # The failed recursive call normally reserves its own current
                # vertex (target), replacing i.  Clean any remaining stale
                # reservation before trying i's next candidate.
                if occupied_next.get(target) == i:
                    del occupied_next[target]
                q_next[i] = None
                continue

            # Improved PIBT: after i deliberately moves away from its goal,
            # pull the detected swap partner into i's old location.
            if (
                rank == 0
                and swap_agent is not None
                and q_next[swap_agent] is None
                and current not in occupied_next
            ):
                q_next[swap_agent] = current
                occupied_next[current] = swap_agent

            return True

        # Failure: reserve a wait action and report INVALID.  When called
        # recursively, this blocks the pusher's attempted target and lets the
        # pusher try a different candidate.
        previous_holder = occupied_next.get(current)
        if previous_holder is not None and previous_holder != i:
            q_next[previous_holder] = None
        occupied_next[current] = i
        q_next[i] = current
        return False

    def _ordered_candidates(self, i: int, current: Vertex) -> List[Vertex]:
        candidates = list(self.graph[current]) + [current]

        if self._rng is None:
            # Python's sort is stable, preserving graph order for equal
            # distances without requiring vertices to be mutually orderable.
            candidates.sort(key=lambda v: self.dist_to_goal[i].get(v, _INF))
            return candidates

        tie_breakers = {v: self._rng.random() for v in candidates}
        candidates.sort(
            key=lambda v: (
                self.dist_to_goal[i].get(v, _INF),
                tie_breakers[v],
            )
        )
        return candidates

    def _swap_possible_and_required(
        self,
        i: int,
        candidates: Sequence[Vertex],
        q_now: JointConfig,
        q_next: Sequence[Optional[Vertex]],
        occupied_now: Dict[Vertex, int],
    ) -> Optional[int]:
        if not candidates or candidates[0] == q_now[i]:
            return None

        best = candidates[0]

        # Usual swap pattern (Fig. 6a,b in the paper).
        j = occupied_now.get(best)
        if (
            j is not None
            and q_next[j] is None
            and self._is_swap_required(i, j, q_now[i], q_now[j], occupied_now)
            and self._is_swap_possible(q_now[j], q_now[i], occupied_now)
        ):
            return j

        # Clearing pattern (Fig. 6c in the paper / official implementation).
        for neighbor in self.graph[q_now[i]]:
            k = occupied_now.get(neighbor)
            if k is None or best == q_now[k]:
                continue
            if (
                self._is_swap_required(k, i, q_now[i], best, occupied_now)
                and self._is_swap_possible(best, q_now[i], occupied_now)
            ):
                return k

        return None

    def _is_swap_required(
        self,
        pusher: int,
        puller: int,
        pusher_origin: Vertex,
        puller_origin: Vertex,
        occupied_now: Dict[Vertex, int],
    ) -> bool:
        pusher_v = pusher_origin
        puller_v = puller_origin
        visited: Set[Tuple[Vertex, Vertex]] = set()

        while self._distance(pusher, puller_v) < self._distance(pusher, pusher_v):
            self._check_deadline()
            state = (pusher_v, puller_v)
            if state in visited:
                return False
            visited.add(state)

            possible: List[Vertex] = []
            for u in self.graph[puller_v]:
                occupant = occupied_now.get(u)
                blocked_goal_leaf = (
                    len(self.graph[u]) == 1
                    and occupant is not None
                    and self.goal_config[occupant] == u
                )
                if u == pusher_v or blocked_goal_leaf:
                    continue
                possible.append(u)

            if len(possible) >= 2:
                return False
            if not possible:
                break

            pusher_v, puller_v = puller_v, possible[0]

        return (
            self._distance(puller, pusher_v) < self._distance(puller, puller_v)
            and (
                self._distance(pusher, pusher_v) == 0
                or self._distance(pusher, puller_v) < self._distance(pusher, pusher_v)
            )
        )

    def _is_swap_possible(
        self,
        pusher_origin: Vertex,
        puller_origin: Vertex,
        occupied_now: Dict[Vertex, int],
    ) -> bool:
        pusher_v = pusher_origin
        puller_v = puller_origin
        visited: Set[Tuple[Vertex, Vertex]] = set()

        while puller_v != pusher_origin:
            self._check_deadline()
            state = (pusher_v, puller_v)
            if state in visited:
                return False
            visited.add(state)

            possible: List[Vertex] = []
            for u in self.graph[puller_v]:
                occupant = occupied_now.get(u)
                blocked_goal_leaf = (
                    len(self.graph[u]) == 1
                    and occupant is not None
                    and self.goal_config[occupant] == u
                )
                if u == pusher_v or blocked_goal_leaf:
                    continue
                possible.append(u)

            if len(possible) >= 2:
                return True
            if not possible:
                return False

            pusher_v, puller_v = puller_v, possible[0]

        return False

    # ------------------------------------------------------------------
    # Graph, validation, and bookkeeping helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_algorithm(value: str) -> str:
        key = value.strip().lower().replace("-", "_").replace(" ", "_")
        if key in {"lacam", "original"}:
            return "lacam"
        if key in {"lacam*", "lacam_star", "star"}:
            return "lacam_star"
        raise ValueError("algorithm must be 'lacam' or 'lacam_star' / 'lacam*'")

    @staticmethod
    def _normalize_objective(value: str) -> str:
        key = value.strip().lower().replace("-", "_").replace(" ", "_")
        if key in {"soc", "sum_of_costs", "sum_of_loss", "sol", "loss"}:
            return "sum_of_loss"
        if key in {"makespan", "mksp"}:
            return "makespan"
        raise ValueError("objective must be 'SOC'/'sum_of_loss' or 'makespan'")

    def _is_undirected(self) -> bool:
        return all(u in self.graph.get(v, []) for u, nbrs in self.graph.items() for v in nbrs)

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        reverse = {v: [] for v in self.graph}
        for u, nbrs in self.graph.items():
            for v in nbrs:
                reverse[v].append(u)
        return reverse

    def _compute_distances_to_goal(self, goal: Vertex) -> Dict[Vertex, int]:
        dist = {goal: 0}
        queue: Deque[Vertex] = deque([goal])
        while queue:
            v = queue.popleft()
            for predecessor in self.reverse_graph[v]:
                if predecessor not in dist:
                    dist[predecessor] = dist[v] + 1
                    queue.append(predecessor)
        return dist

    def _distance(self, i: int, v: Vertex) -> int:
        return self.dist_to_goal[i].get(v, _INF)

    def _is_connected_transition(self, q_from: JointConfig, q_to: JointConfig) -> bool:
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

    def _backtrack(self, node: _HighLevelNode) -> JointPath:
        path: JointPath = []
        current: Optional[_HighLevelNode] = node
        seen: Set[int] = set()
        while current is not None:
            if current.node_id in seen:
                raise RuntimeError("A parent cycle was created during LaCAM* rewrite")
            seen.add(current.node_id)
            path.append(current.config)
            current = current.parent
        path.reverse()
        return path

    def _pack_solution(self, path: JointPath) -> Solution:
        return {frozenset(self.agents): path}

    def _check_deadline(self) -> None:
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            raise _SearchTimeout


# Explicit alias for users who prefer the star name as a class name.  The
# algorithm is still selected by the constructor switch.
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
