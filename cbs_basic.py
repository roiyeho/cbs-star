"""Basic Conflict-Based Search implementation for MAPF."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Hashable, List, Optional, Tuple

import heapq
import itertools
import time


Vertex = Hashable

# Constraint sets use frozenset because they are immutable search-node state
# and can be shared safely between parent and child constraint-tree nodes.
Path = Tuple[Vertex, ...]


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
    """Constraint-tree node containing constraints and single-agent paths."""

    constraints: FrozenSet[Constraint]
    paths: Dict[int, Path]
    cost: int


class CBS:
    """Standard Conflict-Based Search with a deliberately simple low level.

    For the ``sum_of_loss`` objective, every transition costs one except a
    goal-to-goal wait, which costs zero even if the agent later leaves its goal.
    Makespan is also supported. Standard permanent-arrival SOC is intentionally
    not exposed because it is a different objective.

    Each constraint-tree child adds one constraint to one agent and replans
    only that agent. Unlike the optimized implementation, this basic reference
    version scans constraints directly and uses a finite time horizon rather
    than switching to a separate timeless suffix search.
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "sum_of_loss",
        max_runtime_sec: Optional[float] = None,
    ):
        """Initialize the MAPF instance and precompute goal-distance tables."""
        if set(starts) != set(goals):
            raise ValueError("starts and goals must contain the same agents")

        # Normalize harmless spelling variants at the API boundary, while
        # rejecting SOC because it is not the transition-based objective used
        # by this implementation.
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

        # Copy input containers so later caller-side mutations do not alter an
        # active search. Vertices appearing only as neighbors receive an empty
        # adjacency list.
        self.graph = {v: list(neighbors) for v, neighbors in graph.items()}
        self.starts = dict(starts)
        self.goals = dict(goals)
        self.objective = normalized_objective
        self.max_runtime_sec = max_runtime_sec
        self.agents = tuple(sorted(starts))

        self.vertices = set(self.graph)
        for neighbors in self.graph.values():
            self.vertices.update(neighbors)

        for vertex in self.vertices:
            self.graph.setdefault(vertex, [])

        # Reverse-graph BFS provides exact single-agent distances to each goal,
        # which are used as admissible low-level heuristics.
        self.reverse_graph = self._build_reverse_graph()
        self.dist_to_goal = {
            agent: self._compute_distances_to_goal(self.goals[agent])
            for agent in self.agents
        }

    # ------------------------------------------------------------------
    # Graph and objective helpers
    # ------------------------------------------------------------------

    @staticmethod
    def timed_out(deadline: Optional[float]) -> bool:
        """Return whether the optional absolute performance-counter deadline passed."""
        return deadline is not None and time.perf_counter() >= deadline

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        """Build the reverse adjacency list used by backward BFS."""
        reverse = {vertex: [] for vertex in self.vertices}

        for source, neighbors in self.graph.items():
            for target in neighbors:
                reverse.setdefault(target, []).append(source)

        return reverse

    def _compute_distances_to_goal(self, goal: Vertex) -> Dict[Vertex, int]:
        """Compute shortest-path distances by running BFS backward from ``goal``."""
        dist = {goal: 0}
        queue = deque([goal])

        while queue:
            vertex = queue.popleft()

            for predecessor in self.reverse_graph.get(vertex, []):
                if predecessor not in dist:
                    dist[predecessor] = dist[vertex] + 1
                    queue.append(predecessor)

        return dist

    def heuristic(self, agent: int, vertex: Vertex) -> float:
        """Return the exact obstacle-only distance from ``vertex`` to the goal."""
        return self.dist_to_goal[agent].get(vertex, float("inf"))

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
        """Return the accumulated transition cost of one single-agent path."""
        if self.objective == "makespan":
            return len(path) - 1

        return sum(
            self.transition_cost(agent, path[t], path[t + 1])
            for t in range(len(path) - 1)
        )

    def solution_cost(self, paths: Dict[int, Path]) -> int:
        """Return the objective value of a complete set of agent paths."""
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

    @staticmethod
    def loc(path: Path, t: int) -> Vertex:
        """Return a path location, extending the path by waiting at its end."""
        return path[t] if t < len(path) else path[-1]

    # ------------------------------------------------------------------
    # Constraint handling and low-level search
    # ------------------------------------------------------------------

    def safe_terminal(
        self,
        agent: int,
        vertex: Vertex,
        t: int,
        constraints: FrozenSet[Constraint],
    ) -> bool:
        """Return whether ``agent`` can wait at ``vertex`` forever from ``t``.

        Since wait actions are not encoded as self-edge constraints, only a
        future vertex constraint can invalidate terminal waiting.
        """
        for constraint in constraints:
            if constraint.agent != agent or constraint.time < t:
                continue

            if constraint.kind == "vertex" and constraint.u == vertex:
                return False

        return True

    def violates_constraint(
        self,
        agent: int,
        source: Vertex,
        target: Vertex,
        t: int,
        constraints: FrozenSet[Constraint],
    ) -> bool:
        """Return whether transition ``source -> target`` at time ``t`` is forbidden."""
        for constraint in constraints:
            if constraint.agent != agent:
                continue

            if constraint.kind == "vertex":
                # A vertex constraint applies to the location after the move.
                if constraint.time == t + 1 and constraint.u == target:
                    return True

            elif constraint.kind == "edge":
                # An edge constraint applies to the directed traversal that
                # starts at its recorded time.
                if (
                    constraint.time == t
                    and constraint.u == source
                    and constraint.v == target
                ):
                    return True

            else:
                raise ValueError(
                    f"Unknown constraint kind: {constraint.kind}"
                )

        return False

    @staticmethod
    def reconstruct_path(
        parent: Dict[
            Tuple[Vertex, int],
            Optional[Tuple[Vertex, int]],
        ],
        state: Tuple[Vertex, int],
    ) -> Path:
        """Reconstruct a timed path from parent pointers."""
        path: List[Vertex] = []
        current: Optional[Tuple[Vertex, int]] = state

        while current is not None:
            vertex, _t = current
            path.append(vertex)
            current = parent[current]

        path.reverse()
        return tuple(path)

    def low_level_search(
        self,
        agent: int,
        constraints: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[Path], int, str]:
        """Run plain time-expanded A* for one agent.

        Returns ``(path, expansions, status)``, where ``status`` is
        ``"success"``, ``"fail"``, or ``"timeout"``.
        """
        start = self.starts[agent]
        goal = self.goals[agent]
        h_start = self.heuristic(agent, start)

        if h_start == float("inf"):
            return None, 0, "fail"

        # A time-zero vertex constraint invalidates the fixed start state.
        if any(
            constraint.agent == agent
            and constraint.kind == "vertex"
            and constraint.time == 0
            and constraint.u == start
            for constraint in constraints
        ):
            return None, 0, "fail"

        latest_constraint_time = max(
            (
                constraint.time
                for constraint in constraints
                if constraint.agent == agent
            ),
            default=0,
        )

        # After the last relevant temporal constraint, a reachable goal has a
        # simple path of at most |V|-1 moves. This finite bound keeps the basic
        # time-expanded search from generating states forever.
        search_horizon = latest_constraint_time + len(self.vertices) + 1

        counter = itertools.count()
        open_list = [(h_start, 0, next(counter), start, 0)]
        best_g = {(start, 0): 0}
        parent: Dict[
            Tuple[Vertex, int],
            Optional[Tuple[Vertex, int]],
        ] = {(start, 0): None}
        expansions = 0

        while open_list:
            if self.timed_out(deadline):
                return None, expansions, "timeout"

            _f, g, _tie, vertex, t = heapq.heappop(open_list)
            state = (vertex, t)

            # Multiple heap entries may refer to the same timed state. Only
            # the entry matching its current best g-value remains active.
            if g > best_g.get(state, float("inf")):
                continue

            expansions += 1

            if (
                vertex == goal
                and self.safe_terminal(
                    agent,
                    vertex,
                    t,
                    constraints,
                )
            ):
                return (
                    self.reconstruct_path(parent, state),
                    expansions,
                    "success",
                )

            if t >= search_horizon:
                continue

            # The agent may wait or traverse one outgoing graph edge.
            successors = (vertex, *self.graph.get(vertex, ()))

            for target in successors:
                if self.violates_constraint(
                    agent,
                    vertex,
                    target,
                    t,
                    constraints,
                ):
                    continue

                h = self.heuristic(agent, target)
                if h == float("inf"):
                    continue

                next_state = (target, t + 1)
                new_g = g + self.transition_cost(agent, vertex, target)

                if new_g >= best_g.get(next_state, float("inf")):
                    continue

                best_g[next_state] = new_g
                parent[next_state] = state
                heapq.heappush(
                    open_list,
                    (
                        new_g + h,
                        new_g,
                        next(counter),
                        target,
                        t + 1,
                    ),
                )

        return None, expansions, "fail"

    # ------------------------------------------------------------------
    # High-level conflict handling
    # ------------------------------------------------------------------

    def find_first_conflict(
        self,
        paths: Dict[int, Path],
    ) -> Optional[Conflict]:
        """Return the earliest vertex or edge-swap conflict."""
        final_time = max(
            (len(path) - 1 for path in paths.values()),
            default=0,
        )

        for t in range(final_time + 1):
            occupied: Dict[Vertex, int] = {}

            # Return the first vertex conflict in deterministic agent order.
            for agent in self.agents:
                vertex = self.loc(paths[agent], t)

                if vertex in occupied:
                    return Conflict(
                        kind="vertex",
                        a1=occupied[vertex],
                        a2=agent,
                        time=t,
                        vertex=vertex,
                    )

                occupied[vertex] = agent

            if t == final_time:
                continue

            # Check all unordered pairs for opposite directed traversals.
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

    @staticmethod
    def constraint_from_conflict(
        conflict: Conflict,
        agent: int,
    ) -> Constraint:
        """Create the branch constraint for one agent in ``conflict``."""
        if conflict.kind == "vertex":
            return Constraint.vertex(
                agent,
                conflict.vertex,
                conflict.time,
            )

        if conflict.kind == "edge":
            if agent == conflict.a1:
                return Constraint.edge(
                    agent,
                    conflict.u1,
                    conflict.v1,
                    conflict.time,
                )

            if agent == conflict.a2:
                return Constraint.edge(
                    agent,
                    conflict.u2,
                    conflict.v2,
                    conflict.time,
                )

        raise ValueError("Agent is not involved in the conflict.")

    def solve(self, verbose: bool = False):
        """Run CBS and return ``(solution, statistics)``."""
        deadline = (
            time.perf_counter() + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )

        low_level_calls = 0
        low_level_expansions = 0
        ct_expansions = 0
        generated = 0

        def make_info(status: str) -> Dict[str, object]:
            """Build the common statistics dictionary used at every exit."""
            return {
                "status": status,
                "ct_expansions": ct_expansions,
                "generated": generated,
                "low_level_calls": low_level_calls,
                "low_level_expansions": low_level_expansions,
            }

        def run_low_level(
            agent: int,
            constraints: FrozenSet[Constraint],
        ) -> Tuple[Optional[Path], str]:
            """Run one low-level search and update aggregate counters."""
            nonlocal low_level_calls
            nonlocal low_level_expansions

            path, expansions, status = self.low_level_search(
                agent,
                constraints,
                deadline,
            )
            low_level_calls += 1
            low_level_expansions += expansions
            return path, status

        root_constraints: FrozenSet[Constraint] = frozenset()
        root_paths: Dict[int, Path] = {}

        # Root node: plan each agent independently without CBS constraints.
        for agent in self.agents:
            path, status = run_low_level(agent, root_constraints)

            if status == "timeout":
                return None, make_info("timeout")

            if path is None:
                return None, make_info("no_solution_at_root")

            root_paths[agent] = path

        root = CTNode(
            constraints=root_constraints,
            paths=root_paths,
            cost=self.solution_cost(root_paths),
        )

        counter = itertools.count()
        open_list = [(root.cost, next(counter), root)]
        generated = 1

        while open_list:
            if self.timed_out(deadline):
                return None, make_info("timeout")

            _cost, _tie, node = heapq.heappop(open_list)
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
                return node.paths, make_info("solution")

            # Standard CBS creates one child per conflicting agent. Each child
            # adds the corresponding constraint and replans only that agent.
            for agent in (conflict.a1, conflict.a2):
                if self.timed_out(deadline):
                    return None, make_info("timeout")

                new_constraint = self.constraint_from_conflict(
                    conflict,
                    agent,
                )

                if new_constraint in node.constraints:
                    continue

                child_constraints = node.constraints | {new_constraint}
                new_path, status = run_low_level(
                    agent,
                    child_constraints,
                )

                if status == "timeout":
                    return None, make_info("timeout")

                if new_path is None:
                    if verbose:
                        print(f"  child for agent {agent}: pruned")
                    continue

                child_paths = dict(node.paths)
                child_paths[agent] = new_path

                child = CTNode(
                    constraints=child_constraints,
                    paths=child_paths,
                    cost=self.solution_cost(child_paths),
                )

                heapq.heappush(
                    open_list,
                    (child.cost, next(counter), child),
                )
                generated += 1

        return None, make_info("no_solution")
