from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Hashable, List, Optional, Tuple

import heapq
import itertools
import time

Vertex = Hashable
Path = Tuple[Vertex, ...]


@dataclass(frozen=True)
class Constraint:
    kind: str          # "vertex" or "edge"
    agent: int
    time: int
    u: Vertex
    v: Optional[Vertex] = None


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
    constraints: FrozenSet[Constraint]
    paths: Dict[int, Path]
    cost: int


class CBS:
    """Standard Conflict-Based Search.

    The default objective is sum-of-loss: every transition costs one except
    waiting at the agent's goal, which costs zero. Makespan is also supported.
    Standard permanent-arrival SOC is intentionally not exposed because it is
    a different objective.
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "sum_of_loss",
        max_runtime_sec: Optional[float] = None,
    ):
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
                "implemented by this basic CBS solver; use objective="
                "'sum_of_loss'."
            )
        else:
            raise ValueError(
                "Unknown objective "
                f"{objective!r}; expected 'sum_of_loss' or 'makespan'."
            )

        self.graph = graph
        self.starts = starts
        self.goals = goals
        self.objective = normalized_objective
        self.max_runtime_sec = max_runtime_sec

        self.agents = tuple(sorted(starts.keys()))

        self.vertices = set(graph.keys())
        for nbrs in graph.values():
            self.vertices.update(nbrs)

        self.reverse_graph = self._build_reverse_graph()
        self.dist_to_goal = {
            a: self._compute_distances_to_goal(self.goals[a])
            for a in self.agents
        }

    def timed_out(self, deadline: Optional[float]) -> bool:
        return deadline is not None and time.perf_counter() >= deadline

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        reverse = {v: [] for v in self.vertices}

        for u, nbrs in self.graph.items():
            for v in nbrs:
                reverse.setdefault(v, []).append(u)

        return reverse

    def _compute_distances_to_goal(self, goal: Vertex) -> Dict[Vertex, int]:
        dist = {goal: 0}
        q = deque([goal])

        while q:
            v = q.popleft()

            for u in self.reverse_graph.get(v, []):
                if u not in dist:
                    dist[u] = dist[v] + 1
                    q.append(u)

        return dist

    def heuristic(self, agent: int, v: Vertex) -> float:
        return self.dist_to_goal[agent].get(v, float("inf"))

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
        if self.objective == "makespan":
            return len(path) - 1

        return sum(
            self.transition_cost(agent, path[t], path[t + 1])
            for t in range(len(path) - 1)
        )

    def solution_cost(self, paths: Dict[int, Path]) -> int:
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

    def loc(self, path: Path, t: int) -> Vertex:
        if t < len(path):
            return path[t]
        return path[-1]

    def safe_terminal(
        self,
        agent: int,
        v: Vertex,
        t: int,
        constraints: FrozenSet[Constraint],
    ) -> bool:
        """
        Return True iff agent can remain at vertex v forever from time t onward.

        Since this implementation does not encode wait actions as self-edge
        constraints, only future vertex constraints can invalidate terminal
        waiting.
        """
        for c in constraints:
            if c.agent != agent or c.time < t:
                continue

            # Future vertex constraint: agent cannot remain at its terminal
            # location.
            if c.kind == "vertex" and c.u == v:
                return False

        return True

    def violates_constraint(
        self,
        agent: int,
        u: Vertex,
        v: Vertex,
        t: int,
        constraints: FrozenSet[Constraint],
    ) -> bool:
        """
        Check whether transition u -> v from time t to t+1 violates a
        constraint.
        """
        for c in constraints:
            if c.agent != agent:
                continue

            if c.kind == "vertex":
                # Agent is forbidden from being at c.u at time c.time.
                if c.time == t + 1 and c.u == v:
                    return True

            elif c.kind == "edge":
                # Agent is forbidden from traversing c.u -> c.v between
                # c.time and c.time+1.
                if c.time == t and c.u == u and c.v == v:
                    return True

            else:
                raise ValueError(f"Unknown constraint kind: {c.kind}")

        return False

    def low_level_search(
        self,
        agent: int,
        constraints: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[Path], int, str]:
        """
        Plain time-expanded A* for a single agent.

        Returns:
            path, expansions, status

        where status is one of:
            "success", "fail", "timeout"
        """
        start = self.starts[agent]
        goal = self.goals[agent]

        if self.heuristic(agent, start) == float("inf"):
            return None, 0, "fail"

        latest_constraint_time = max(
            [c.time for c in constraints if c.agent == agent],
            default=0,
        )

        # Low-level search horizon in time steps.
        # After the last relevant constraint, if the goal is reachable, a simple
        # path to the goal requires at most |V|-1 moves.
        search_horizon = latest_constraint_time + len(self.vertices) + 1

        counter = itertools.count()
        OPEN = []

        h0 = self.heuristic(agent, start)
        heapq.heappush(OPEN, (h0, 0, next(counter), start, 0))

        best = {(start, 0): 0}
        parent = {(start, 0): None}

        expansions = 0

        while OPEN:
            if self.timed_out(deadline):
                return None, expansions, "timeout"

            _f, g, _idx, v, t = heapq.heappop(OPEN)

            # Skip stale heap entries.
            if g > best.get((v, t), float("inf")):
                continue

            expansions += 1

            if v == goal and self.safe_terminal(agent, v, t, constraints):
                return self.reconstruct_path(parent, (v, t)), expansions, "success"

            if t >= search_horizon:
                continue

            successors = [v] + list(self.graph.get(v, []))  # wait + move

            for v_next in successors:
                if self.violates_constraint(agent, v, v_next, t, constraints):
                    continue

                h = self.heuristic(agent, v_next)
                if h == float("inf"):
                    continue

                t_next = t + 1
                g_next = g + self.transition_cost(agent, v, v_next)
                state_next = (v_next, t_next)

                if g_next < best.get(state_next, float("inf")):
                    best[state_next] = g_next
                    parent[state_next] = (v, t)

                    heapq.heappush(
                        OPEN,
                        (g_next + h, g_next, next(counter), v_next, t_next),
                    )

        return None, expansions, "fail"

    def reconstruct_path(
        self,
        parent: Dict[Tuple[Vertex, int], Optional[Tuple[Vertex, int]]],
        state: Tuple[Vertex, int],
    ) -> Path:
        path = []

        while state is not None:
            v, _t = state
            path.append(v)
            state = parent[state]

        path.reverse()
        return tuple(path)

    def find_first_conflict(self, paths: Dict[int, Path]) -> Optional[Conflict]:
        T = max(len(p) - 1 for p in paths.values())

        for t in range(T + 1):
            occupied = {}

            # Vertex conflicts.
            for a in self.agents:
                v = self.loc(paths[a], t)

                if v in occupied:
                    return Conflict(
                        kind="vertex",
                        a1=occupied[v],
                        a2=a,
                        time=t,
                        vertex=v,
                    )

                occupied[v] = a

            # Edge-swap conflicts.
            if t < T:
                for i, a1 in enumerate(self.agents):
                    for a2 in self.agents[i + 1:]:
                        u1 = self.loc(paths[a1], t)
                        v1 = self.loc(paths[a1], t + 1)

                        u2 = self.loc(paths[a2], t)
                        v2 = self.loc(paths[a2], t + 1)

                        if (
                            u1 != v1
                            and u2 != v2
                            and u1 == v2
                            and u2 == v1
                        ):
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
        conflict: Conflict,
        agent: int,
    ) -> Constraint:
        if conflict.kind == "vertex":
            return Constraint(
                kind="vertex",
                agent=agent,
                time=conflict.time,
                u=conflict.vertex,
            )

        if conflict.kind == "edge":
            if agent == conflict.a1:
                return Constraint(
                    kind="edge",
                    agent=agent,
                    time=conflict.time,
                    u=conflict.u1,
                    v=conflict.v1,
                )

            if agent == conflict.a2:
                return Constraint(
                    kind="edge",
                    agent=agent,
                    time=conflict.time,
                    u=conflict.u2,
                    v=conflict.v2,
                )

        raise ValueError("Agent is not involved in the conflict.")

    def solve(self, verbose: bool = False):
        deadline = (
            time.perf_counter() + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )

        low_level_calls = 0
        low_level_expansions = 0

        root_constraints = frozenset()
        root_paths = {}

        # Root node: plan each agent independently.
        for a in self.agents:
            path, expansions, ll_status = self.low_level_search(
                a,
                root_constraints,
                deadline,
            )

            low_level_calls += 1
            low_level_expansions += expansions

            if ll_status == "timeout":
                return None, {
                    "status": "timeout",
                    "ct_expansions": 0,
                    "generated": 0,
                    "low_level_calls": low_level_calls,
                    "low_level_expansions": low_level_expansions,
                }

            if path is None:
                return None, {
                    "status": "no_solution_at_root",
                    "ct_expansions": 0,
                    "generated": 0,
                    "low_level_calls": low_level_calls,
                    "low_level_expansions": low_level_expansions,
                }

            root_paths[a] = path

        root = CTNode(
            constraints=root_constraints,
            paths=root_paths,
            cost=self.solution_cost(root_paths),
        )

        counter = itertools.count()
        OPEN = []
        heapq.heappush(OPEN, (root.cost, next(counter), root))

        ct_expansions = 0
        generated = 1

        while OPEN:
            if self.timed_out(deadline):
                return None, {
                    "status": "timeout",
                    "ct_expansions": ct_expansions,
                    "generated": generated,
                    "low_level_calls": low_level_calls,
                    "low_level_expansions": low_level_expansions,
                }

            _cost, _idx, node = heapq.heappop(OPEN)
            ct_expansions += 1

            conflict = self.find_first_conflict(node.paths)

            if verbose:
                print(
                    f"Expand CT node {ct_expansions}: "
                    f"cost={node.cost}, "
                    f"constraints={len(node.constraints)}, "
                    f"conflict={conflict}"
                )

            if conflict is None:
                return node.paths, {
                    "status": "solution",
                    "ct_expansions": ct_expansions,
                    "generated": generated,
                    "low_level_calls": low_level_calls,
                    "low_level_expansions": low_level_expansions,
                }

            for a in (conflict.a1, conflict.a2):
                if self.timed_out(deadline):
                    return None, {
                        "status": "timeout",
                        "ct_expansions": ct_expansions,
                        "generated": generated,
                        "low_level_calls": low_level_calls,
                        "low_level_expansions": low_level_expansions,
                    }

                new_constraint = self.constraint_from_conflict(conflict, a)

                if new_constraint in node.constraints:
                    continue

                new_constraints = frozenset(set(node.constraints) | {new_constraint})

                new_path, expansions, ll_status = self.low_level_search(
                    a,
                    new_constraints,
                    deadline,
                )

                low_level_calls += 1
                low_level_expansions += expansions

                if ll_status == "timeout":
                    return None, {
                        "status": "timeout",
                        "ct_expansions": ct_expansions,
                        "generated": generated,
                        "low_level_calls": low_level_calls,
                        "low_level_expansions": low_level_expansions,
                    }

                if new_path is None:
                    if verbose:
                        print(f"  child for agent {a}: pruned")
                    continue

                new_paths = dict(node.paths)
                new_paths[a] = new_path

                child = CTNode(
                    constraints=new_constraints,
                    paths=new_paths,
                    cost=self.solution_cost(new_paths),
                )

                heapq.heappush(OPEN, (child.cost, next(counter), child))
                generated += 1

        return None, {
            "status": "no_solution",
            "ct_expansions": ct_expansions,
            "generated": generated,
            "low_level_calls": low_level_calls,
            "low_level_expansions": low_level_expansions,
        }