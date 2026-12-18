"""MAPF instance, objective costs, distances and path representations."""

from __future__ import annotations

from collections import deque
from typing import Dict, FrozenSet, Hashable, List, Optional, Tuple, Union
import time

Vertex = Hashable

# Meta-agents, partitions, and constraint sets use frozenset because they are
# immutable search-node state and must be hashable (e.g., meta-agents are
# themselves stored inside the partition set and used in cache keys).
MetaAgent = FrozenSet[int]

# A singleton can store bare vertices internally. Joint paths store one tuple per timestep.
JointConfig = Tuple[Vertex, ...]
SinglePath = List[Vertex]
JointPath = List[JointConfig]
InternalPath = Union[SinglePath, JointPath]


class MAPFProblem:
    """Store the graph, agent assignments, objective and goal-distance tables."""

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "sum_of_loss",
    ):
        """Initialize the MAPF instance and precompute goal-distance tables."""
        self.graph = {vertex: list(neighbors) for vertex, neighbors in graph.items()}
        self.starts = dict(starts)
        self.goals = dict(goals)
        self.agents = tuple(sorted(starts.keys()))
        # Normalize harmless spelling variants at the API boundary while
        # preserving the distinction between standard SOC and sum of loss.
        objective_key = objective.strip().lower().replace("-", "_").replace(" ", "_")
        objective_aliases = {
            "soc": "SOC",
            "sum_of_costs": "SOC",
            "sum_of_loss": "sum_of_loss",
            "sol": "sum_of_loss",
            "makespan": "makespan",
        }
        if objective_key not in objective_aliases:
            supported_objectives = "SOC, sum_of_loss, or makespan"
            raise ValueError(f"Unknown objective {objective!r}; expected {supported_objectives}.")
        self.objective = objective_aliases[objective_key]
        # Include vertices that appear only as neighbors so every vertex has
        # an explicit adjacency-list entry.
        self.vertices = set(self.graph.keys())
        for neighbors in self.graph.values():
            self.vertices.update(neighbors)

        for vertex in self.vertices:
            self.graph.setdefault(vertex, [])

        # Reverse-graph BFS provides exact single-agent distances to each goal,
        # which are used as admissible low-level heuristics.
        self.reverse_graph = self._build_reverse_graph()
        self.distances_to_goal = {
            agent: self._compute_distances_to_goal(self.goals[agent]) for agent in self.agents
        }

        # Use one stable ordering for the coordinates of each meta-agent.
        self._agent_order_cache: Dict[MetaAgent, Tuple[int, ...]] = {}

    def solution_cost(self, paths: Dict[MetaAgent, JointPath]) -> int:
        """Evaluate a solution whose paths use the public joint format."""
        return self._aggregate_costs(paths, self.path_cost)

    def internal_solution_cost(self, paths: Dict[MetaAgent, InternalPath]) -> int:
        """Evaluate a CT node using its singleton and joint path representations."""
        return self._aggregate_costs(paths, self.internal_path_cost)

    def internal_path_cost(
        self,
        meta_agent: MetaAgent,
        path: InternalPath,
    ) -> int:
        """Return path cost for the hybrid internal representation.

        Singleton paths store vertices directly to avoid one-element tuples;
        merged paths store joint configurations in deterministic agent order.
        """
        if len(meta_agent) == 1:
            agent = next(iter(meta_agent))
            goal = self.goals[agent]

            # For SOC, a temporary visit to the goal does not end the path cost.
            if self.objective == "SOC":
                last_away_time = max(
                    (time_step for time_step, vertex in enumerate(path) if vertex != goal),
                    default=-1,
                )
                return 0 if last_away_time < 0 else last_away_time + 1

            # SOL charges a wait only when the agent is away from its goal.
            if self.objective == "sum_of_loss":
                return sum(
                    0 if path[step_index] == goal and path[step_index + 1] == goal else 1
                    for step_index in range(len(path) - 1)
                )

            if self.objective == "makespan":
                return len(path) - 1

            raise ValueError(f"Unknown objective: {self.objective}")

        return self.path_cost(meta_agent, path)

    def path_cost(self, meta_agent: MetaAgent, path: JointPath) -> int:
        """Return the cost of a public joint-format path."""
        if self.objective == "SOC":
            goal_configuration = self.goal_configuration(meta_agent)
            total = 0

            # Find each agent’s final arrival independently in the joint path.
            for agent_index in range(len(goal_configuration)):
                last_away_time = max(
                    (
                        time_step
                        for time_step, configuration in enumerate(path)
                        if configuration[agent_index] != goal_configuration[agent_index]
                    ),
                    default=-1,
                )
                if last_away_time >= 0:
                    total += last_away_time + 1
            return total

        return sum(
            self.transition_cost(meta_agent, path[step_index], path[step_index + 1])
            for step_index in range(len(path) - 1)
        )

    def transition_cost(
        self, meta_agent: MetaAgent, configuration: JointConfig, next_configuration: JointConfig
    ) -> int:
        """Return an additive transition cost for non-SOC objectives."""
        if self.objective == "makespan":
            return 1

        # An agent contributes zero only when both endpoints are its goal.
        if self.objective == "sum_of_loss":
            goal_configuration = self.goal_configuration(meta_agent)
            return sum(
                (
                    0
                    if configuration[agent_index] == goal_configuration[agent_index]
                    and next_configuration[agent_index] == goal_configuration[agent_index]
                    else 1
                )
                for agent_index in range(len(configuration))
            )

        raise ValueError("SOC uses the settlement-state low-level search.")

    def single_agent_transition_cost(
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

    def heuristic(self, meta_agent: MetaAgent, configuration: JointConfig) -> int:
        """Estimate remaining cost from exact independent-agent distances."""
        agents = self.ordered_agents(meta_agent)

        # Independent distances give a lower bound even when paths later conflict.
        if self.objective in {"SOC", "sum_of_loss"}:
            return sum(
                self.distances_to_goal[agent].get(configuration[agent_index], 10**9)
                for agent_index, agent in enumerate(agents)
            )

        if self.objective == "makespan":
            return max(
                self.distances_to_goal[agent].get(configuration[agent_index], 10**9)
                for agent_index, agent in enumerate(agents)
            )

        raise ValueError(f"Unknown objective: {self.objective}")

    def export_solution(
        self,
        paths: Dict[MetaAgent, InternalPath],
    ) -> Dict[MetaAgent, JointPath]:
        """Convert every internal path to the public joint-path representation."""
        return {
            meta_agent: self.export_path(meta_agent, path) for meta_agent, path in paths.items()
        }

    def export_path(
        self,
        meta_agent: MetaAgent,
        path: InternalPath,
    ) -> JointPath:
        """Convert an internal singleton or joint path to public joint format."""

        # Wrap singleton vertices so all exported paths contain joint configurations.
        if len(meta_agent) == 1:
            return [(vertex,) for vertex in path]
        return list(path)

    def start_configuration(self, meta_agent: MetaAgent) -> JointConfig:
        """Return the joint start configuration of meta-agent ``meta_agent``."""
        return tuple(self.starts[agent] for agent in self.ordered_agents(meta_agent))

    def goal_configuration(self, meta_agent: MetaAgent) -> JointConfig:
        """Return the joint goal configuration of meta-agent ``meta_agent``."""
        return tuple(self.goals[agent] for agent in self.ordered_agents(meta_agent))

    def ordered_agents(self, meta_agent: MetaAgent) -> Tuple[int, ...]:
        """Return the cached stable agent ordering of meta-agent ``meta_agent``."""
        agent_order = self._agent_order_cache.get(meta_agent)
        if agent_order is None:
            agent_order = tuple(sorted(meta_agent))
            self._agent_order_cache[meta_agent] = agent_order
        return agent_order

    @staticmethod
    def configuration_at(path: InternalPath, time_step: int) -> Hashable:
        """Return the path location at ``time_step``, extending the final location forever."""
        return path[time_step] if time_step < len(path) else path[-1]

    def check_time_limit(self, time_limit: Optional[float]) -> None:
        """Raise ``SearchTimeout`` when the solver reaches its time limit."""
        if self.timed_out(time_limit):
            raise SearchTimeout

    def timed_out(self, time_limit: Optional[float]) -> bool:
        """Return whether the solver has reached its wall-clock time limit."""
        return time_limit is not None and time.perf_counter() >= time_limit

    def _aggregate_costs(self, paths, cost):
        """Take the longest path for makespan or sum group costs for SOL and SOC."""
        if self.objective == "makespan":
            return max((len(path) - 1 for path in paths.values()), default=0)
        return sum(cost(meta_agent, path) for meta_agent, path in paths.items())

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        """Build the reverse adjacency list used by backward BFS."""
        reverse_graph = {vertex: [] for vertex in self.vertices}

        for predecessor, neighbors in self.graph.items():
            for vertex in neighbors:
                reverse_graph.setdefault(vertex, []).append(predecessor)

        return reverse_graph

    def _compute_distances_to_goal(self, goal: Vertex) -> Dict[Vertex, int]:
        """
        Compute shortest-path distances from every reachable vertex to the given
        goal vertex by running BFS backward from the goal.
        """
        distances = {goal: 0}
        frontier = deque([goal])

        # Reverse edges let one BFS compute distances to the goal on directed graphs.
        while frontier:
            vertex = frontier.popleft()

            for predecessor in self.reverse_graph.get(vertex, []):
                if predecessor not in distances:
                    distances[predecessor] = distances[vertex] + 1
                    frontier.append(predecessor)

        return distances


class SearchTimeout(Exception):
    """Raised internally when the solver reaches its time limit."""
