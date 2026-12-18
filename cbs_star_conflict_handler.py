"""Earliest conflict selection, splitting constraints and bypass scoring."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Hashable, Optional, Tuple

from cbs_star_mapf_problem import InternalPath, MetaAgent, SearchTimeout, Vertex

ConflictSignature = Tuple[Hashable, ...]


class ConflictHandler:
    """Detect, count and translate conflicts between meta-agents."""

    def __init__(self, agents):
        """Keep a fixed agent order for deterministic conflict selection."""
        self.agents = agents

    def find_first_conflict(
        self,
        paths: Dict[MetaAgent, InternalPath],
    ) -> Optional[Conflict]:
        """Return the earliest vertex or edge-swap conflict in ``paths``.

        Per timestep, hash maps index occupied vertices and directed moves, so
        conflict detection takes O(Tn) rather than comparing every agent pair.
        Singleton paths are accessed directly; merged paths use local indices.
        """
        views = self._build_agent_views(paths)
        final_time = max(
            (len(path) - 1 for path, _index, _singleton in views.values()),
            default=0,
        )

        for time_step in range(final_time + 1):
            # Check vertex conflicts before moves leaving this timestep.
            first_agent_at_vertex: Dict[Vertex, int] = {}
            best_vertex_conflict: Optional[Tuple[int, int, Vertex]] = None

            for agent in self.agents:
                vertex = self._vertex_at(views[agent], time_step)
                occupant = first_agent_at_vertex.get(vertex)
                if occupant is None:
                    first_agent_at_vertex[vertex] = agent
                    continue

                # Break ties by agent IDs so vertex labels need only be hashable.
                candidate = (occupant, agent, vertex)
                if best_vertex_conflict is None or candidate[:2] < best_vertex_conflict[:2]:
                    best_vertex_conflict = candidate

            if best_vertex_conflict is not None:
                first_agent, second_agent, vertex = best_vertex_conflict
                return Conflict(
                    kind="vertex",
                    first_agent=first_agent,
                    second_agent=second_agent,
                    time=time_step,
                    vertex=vertex,
                )

            if time_step == final_time:
                continue

            # Index directed moves. A previously seen reverse move identifies a swap.
            agent_by_move: Dict[Tuple[Vertex, Vertex], int] = {}
            best_edge_swap: Optional[Tuple[int, int, Vertex, Vertex, Vertex, Vertex]] = None

            for agent in self.agents:
                view = views[agent]
                source = self._vertex_at(view, time_step)
                target = self._vertex_at(view, time_step + 1)
                if source == target:
                    continue

                # Keep both edge directions aligned with the sorted pair of agent IDs.
                other_agent = agent_by_move.get((target, source))
                if other_agent is not None:
                    if other_agent < agent:
                        candidate = (other_agent, agent, target, source, source, target)
                    else:
                        candidate = (agent, other_agent, source, target, target, source)

                    if best_edge_swap is None or candidate[:2] < best_edge_swap[:2]:
                        best_edge_swap = candidate

                agent_by_move[(source, target)] = agent

            if best_edge_swap is not None:
                (
                    first_agent,
                    second_agent,
                    first_source,
                    first_target,
                    second_source,
                    second_target,
                ) = best_edge_swap
                return Conflict(
                    kind="edge",
                    first_agent=first_agent,
                    second_agent=second_agent,
                    time=time_step,
                    first_source=first_source,
                    first_target=first_target,
                    second_source=second_source,
                    second_target=second_target,
                )

        return None

    def count_conflicts(
        self,
        paths: Dict[MetaAgent, InternalPath],
        time_limit: Optional[float] = None,
        stop_at: Optional[int] = None,
    ) -> int:
        """Count pairwise vertex and swap events through the final path time.

        Extend shorter paths by goal waiting. Internally valid meta-agent
        paths have no internal conflicts, so these are inter-group events.
        Each triple occupancy contributes three pairwise vertex conflicts.
        With stop_at, return early once a candidate cannot strictly improve
        on the parent's count. A return below stop_at is always the exact count.
        """
        views = self._build_agent_views(paths)
        final_time = max(
            (len(path) - 1 for path, _local_index, _singleton in views.values()), default=0
        )
        conflict_count = 0

        for time_step in range(final_time + 1):
            if time_limit is not None and time.perf_counter() >= time_limit:
                raise SearchTimeout

            # Reset the occupancy and movement counts for each timestep.
            occupancy_counts: Dict[Vertex, int] = {}
            move_counts: Dict[Tuple[Vertex, Vertex], int] = {}

            for agent in self.agents:
                view = views[agent]
                source = self._vertex_at(view, time_step)

                # Each previous occupant forms one new conflicting pair with this agent.
                previous_occupants = occupancy_counts.get(source, 0)
                conflict_count += previous_occupants
                occupancy_counts[source] = previous_occupants + 1

                # Count each swap once, when the second directed move is seen.
                if time_step < final_time:
                    target = self._vertex_at(view, time_step + 1)
                    if source != target:
                        conflict_count += move_counts.get((target, source), 0)
                        move = (source, target)
                        move_counts[move] = move_counts.get(move, 0) + 1

                # Stop as soon as the candidate can no longer improve on the parent.
                if stop_at is not None and conflict_count >= stop_at:
                    return conflict_count

        return conflict_count

    def constraint_from_conflict(
        self,
        conflict: Conflict,
        agent: int,
    ) -> Constraint:
        """Create the branch constraint for agent ``agent`` from conflict ``conflict``."""
        if conflict.kind == "vertex":
            return Constraint.vertex(agent, conflict.vertex, conflict.time)

        # For a swap, forbid the directed move of the agent selected for this branch.
        if conflict.kind == "edge":
            if agent == conflict.first_agent:
                return Constraint.edge(
                    agent, conflict.first_source, conflict.first_target, conflict.time
                )

            if agent == conflict.second_agent:
                return Constraint.edge(
                    agent, conflict.second_source, conflict.second_target, conflict.time
                )

        raise ValueError("Agent is not involved in the conflict.")

    @staticmethod
    def spatial_conflict_signature(conflict: Conflict) -> ConflictSignature:
        """Identify the individual agents and spatial conflict, ignoring time.

        Normalize agent ordering without ordering vertices (which may be
        arbitrary hashable objects). Preserve each agent's directed edge.
        """
        first_agent, second_agent = conflict.first_agent, conflict.second_agent
        if conflict.kind == "vertex":
            return (
                "vertex",
                min(first_agent, second_agent),
                max(first_agent, second_agent),
                conflict.vertex,
            )

        if conflict.kind == "edge":
            first_edge = (first_agent, conflict.first_source, conflict.first_target)
            second_edge = (second_agent, conflict.second_source, conflict.second_target)
            if first_agent > second_agent:
                first_edge, second_edge = second_edge, first_edge
            return ("edge", first_edge, second_edge)
        raise ValueError(f"Unknown conflict type: {conflict.kind!r}")

    def _build_agent_views(
        self,
        paths: Dict[MetaAgent, InternalPath],
    ) -> Dict[int, Tuple[InternalPath, int, bool]]:
        """Build constant-time per-agent views into singleton and joint paths."""
        views: Dict[int, Tuple[InternalPath, int, bool]] = {}
        for meta_agent, path in paths.items():
            agents = tuple(sorted(meta_agent))

            # Singleton paths store bare vertices. Joint paths use sorted agent order.
            if len(agents) == 1:
                views[agents[0]] = (path, 0, True)
                continue
            for local_index, agent in enumerate(agents):
                views[agent] = (path, local_index, False)

        return views

    @staticmethod
    def _vertex_at(
        view: Tuple[InternalPath, int, bool],
        time_step: int,
    ) -> Vertex:
        """Return one agent location through its precomputed internal-path view."""
        path, local_index, is_singleton = view
        position = path[time_step] if time_step < len(path) else path[-1]
        return position if is_singleton else position[local_index]


@dataclass(frozen=True)
class Constraint:
    """Vertex or directed-edge constraint imposed on one agent."""

    kind: str  # "vertex" or "edge"
    agent: int
    time: int
    source: Vertex  # vertex for vertex constraints; source for edge constraints
    target: Optional[Vertex] = None  # target for edge constraints

    @staticmethod
    def vertex(agent: int, vertex: Vertex, time_step: int) -> "Constraint":
        """Create a constraint forbidding ``agent`` from vertex ``vertex`` at ``time_step``."""
        return Constraint(kind="vertex", agent=agent, time=time_step, source=vertex)

    @staticmethod
    def edge(agent: int, source: Vertex, target: Vertex, time_step: int) -> "Constraint":
        """Create a constraint forbidding traversal ``source -> target`` starting at ``time_step``."""
        return Constraint(kind="edge", agent=agent, time=time_step, source=source, target=target)


@dataclass(frozen=True)
class Conflict:
    """First detected vertex or edge-swap conflict between two agents."""

    kind: str  # "vertex" or "edge"
    first_agent: int
    second_agent: int
    time: int
    vertex: Optional[Vertex] = None
    first_source: Optional[Vertex] = None
    first_target: Optional[Vertex] = None
    second_source: Optional[Vertex] = None
    second_target: Optional[Vertex] = None
