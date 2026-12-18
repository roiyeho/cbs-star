"""CBS* low-level planning for sum of loss, makespan and sum of costs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterator, List, Optional, Set, Tuple
import heapq
import itertools

from cbs_star_conflict_handler import Constraint
from cbs_star_mapf_problem import (
    InternalPath,
    JointConfig,
    JointPath,
    MAPFProblem,
    MetaAgent,
    SearchTimeout,
    SinglePath,
    Vertex,
)


class LowLevelSearch:
    """Plan optimal paths for a meta-agent under its current CT constraints."""

    def __init__(self, problem: MAPFProblem):
        """Bind the planner and its caches to one fixed problem instance."""
        self.problem = problem
        self.cache = LowLevelCache()

    def plan(self, meta_agent, constraints, time_limit=None):
        """Return internal path, expansion count, status and cache-hit flag."""
        # Other groups' constraints cannot affect this search or its cache key.
        relevant_constraints = frozenset(
            constraint for constraint in constraints if constraint.agent in meta_agent
        )

        # A cached failure is conclusive. Only a missing entry requires another search.
        cached_result = self.cache.get_plan(meta_agent, relevant_constraints)
        if cached_result is not None:
            path, status = cached_result
            return path, 0, status, True

        path, expansions, status = self._low_level_search(
            meta_agent, relevant_constraints, time_limit
        )

        if status != "timeout":
            self.cache.store_plan(meta_agent, relevant_constraints, path, status)
        return path, expansions, status, False

    def _low_level_search(
        self,
        meta_agent: MetaAgent,
        constraints: FrozenSet[Constraint],
        time_limit: Optional[float] = None,
    ) -> Tuple[Optional[InternalPath], int, str]:
        """Select the state representation for this objective and group size."""
        # SOC tracks which agents have permanently settled at their goals.
        if self.problem.objective == "SOC":
            path, expansions, status = self._soc_search(meta_agent, constraints, time_limit)

            # The high-level search stores singleton paths as bare vertices.
            if path is not None and len(meta_agent) == 1:
                return [configuration[0] for configuration in path], expansions, status
            return path, expansions, status

        # SOL and makespan can use the same additive transition search.
        if len(meta_agent) == 1:
            return self._single_agent_search(meta_agent, constraints, time_limit)
        return self._joint_search(meta_agent, constraints, time_limit)

    def _joint_search(
        self, meta_agent: MetaAgent, constraints: FrozenSet[Constraint], time_limit: Optional[float]
    ) -> Tuple[Optional[JointPath], int, str]:
        """Run Algorithm 3 on joint configurations for SOL or makespan."""
        start_configuration = self.problem.start_configuration(meta_agent)
        goal_configuration = self.problem.goal_configuration(meta_agent)
        h_start = self.problem.heuristic(meta_agent, start_configuration)

        if h_start >= 10**9:
            return None, 0, "fail"

        constraint_index = self._compile_constraints(meta_agent, constraints)

        # Reject a vertex constraint on the initial configuration immediately.
        for local_index, source in enumerate(start_configuration):
            if source in constraint_index.vertex.get((local_index, 0), frozenset()):
                return None, 0, "fail"

        tie_breaker = itertools.count()
        start_state = (start_configuration, 0)

        # f, h, g, tie, configuration, time
        OPEN = [(h_start, h_start, 0, next(tie_breaker), start_configuration, 0)]

        # Best-g suppression happens before insertion into OPEN.
        best_g: Dict[Tuple[JointConfig, int], int] = {start_state: 0}
        parent: Dict[
            Tuple[JointConfig, int],
            Optional[Tuple[JointConfig, int]],
        ] = {start_state: None}

        best_path: Optional[JointPath] = None
        best_cost = 10**18
        expansions = 0

        try:
            while OPEN:
                self.problem.check_time_limit(time_limit)
                f, _h, g, _tie_breaker, configuration, time_step = heapq.heappop(OPEN)
                current_state = (configuration, time_step)

                if g != best_g.get(current_state):
                    continue

                # The cheapest remaining lower bound certifies the best complete path.
                if best_path is not None and best_cost <= f:
                    return best_path, expansions, "success"

                expansions += 1

                # Accept arrival only if waiting at the goal satisfies all future constraints.
                if configuration == goal_configuration and self._can_wait_at_goal(
                    configuration, time_step, constraint_index
                ):
                    return (
                        self._reconstruct_path(current_state, parent, timed=True),
                        expansions,
                        "success",
                    )

                # After the last constraint, search the finite configuration graph for a suffix.
                if constraint_index.latest_time < time_step:
                    suffix, suffix_cost, suffix_expansions, suffix_status = (
                        self._shortest_path_no_time(
                            meta_agent, configuration, goal_configuration, time_limit
                        )
                    )
                    expansions += suffix_expansions

                    if suffix_status == "timeout":
                        return None, expansions, "timeout"

                    # The shared configuration belongs to both paths. Include it only once.
                    if suffix is not None and g + suffix_cost < best_cost:
                        prefix = self._reconstruct_path(current_state, parent, timed=True)
                        best_path = prefix + suffix[1:]
                        best_cost = g + suffix_cost

                    # Do not create unbounded time states after all relevant
                    # temporal constraints have expired.
                    continue

                # Before the horizon, the same configuration at two times can have different
                # legal moves.
                for next_configuration in self._joint_successors(
                    configuration,
                    constraint_index=constraint_index,
                    time_step=time_step,
                    time_limit=time_limit,
                ):
                    next_state = (next_configuration, time_step + 1)
                    new_g = g + self.problem.transition_cost(
                        meta_agent, configuration, next_configuration
                    )

                    if new_g >= best_g.get(next_state, 10**18):
                        continue

                    best_g[next_state] = new_g
                    parent[next_state] = current_state
                    h = self.problem.heuristic(meta_agent, next_configuration)
                    heapq.heappush(
                        OPEN,
                        (new_g + h, h, new_g, next(tie_breaker), next_configuration, time_step + 1),
                    )

        except SearchTimeout:
            return None, expansions, "timeout"

        if best_path is not None:
            return best_path, expansions, "success"

        return None, expansions, "fail"

    def _shortest_path_no_time(
        self,
        meta_agent,
        start_configuration,
        goal_configuration,
        time_limit=None,
        *,
        settled_mask=None,
    ):
        """Reuse or compute a joint suffix after all temporal constraints expire."""
        if self.problem.timed_out(time_limit):
            return None, 0, 0, "timeout"

        # An empty SOC mask (zero) differs from the absence of settlement tracking.
        cache_key = (meta_agent, start_configuration, goal_configuration, settled_mask)
        cached_result = self.cache.get_suffix(cache_key)
        if cached_result is not None:
            path, suffix_cost, status = cached_result
            return path, suffix_cost, 0, status

        if settled_mask is None:
            path, suffix_cost, expansions, status = self._timeless_astar(
                meta_agent, start_configuration, goal_configuration, time_limit
            )
        else:
            path, suffix_cost, expansions, status = self._soc_timeless_astar(
                meta_agent, start_configuration, settled_mask, time_limit
            )

        if status != "timeout":
            self.cache.store_suffix(cache_key, path, suffix_cost, expansions, status)
        return path, suffix_cost, expansions, status

    def _timeless_astar(
        self,
        meta_agent: MetaAgent,
        start_configuration: JointConfig,
        goal_configuration: JointConfig,
        time_limit: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, int, str]:
        """A* in the finite timeless joint-configuration graph."""
        h_start = self.problem.heuristic(meta_agent, start_configuration)
        if h_start >= 10**9:
            return None, 0, 0, "fail"

        tie_breaker = itertools.count()
        # f, h, g, tie, configuration
        OPEN = [(h_start, h_start, 0, next(tie_breaker), start_configuration)]
        best_g = {start_configuration: 0}
        parent: Dict[JointConfig, Optional[JointConfig]] = {start_configuration: None}
        expansions = 0

        try:
            while OPEN:
                self.problem.check_time_limit(time_limit)
                _f, _h, g, _tie, configuration = heapq.heappop(OPEN)

                if g != best_g.get(configuration):
                    continue

                expansions += 1

                if configuration == goal_configuration:
                    return self._reconstruct_path(configuration, parent), g, expansions, "success"

                # Without time constraints, only a cheaper arrival can improve a configuration.
                for next_configuration in self._joint_successors(
                    configuration,
                    time_limit=time_limit,
                ):
                    new_g = g + self.problem.transition_cost(
                        meta_agent, configuration, next_configuration
                    )
                    if new_g >= best_g.get(next_configuration, 10**18):
                        continue

                    best_g[next_configuration] = new_g
                    parent[next_configuration] = configuration
                    h = self.problem.heuristic(meta_agent, next_configuration)
                    heapq.heappush(
                        OPEN,
                        (new_g + h, h, new_g, next(tie_breaker), next_configuration),
                    )

        except SearchTimeout:
            return None, 0, expansions, "timeout"

        return None, 0, expansions, "fail"

    def _single_agent_search(
        self,
        meta_agent: MetaAgent,
        constraints: FrozenSet[Constraint],
        time_limit: Optional[float] = None,
    ) -> Tuple[Optional[SinglePath], int, str]:
        """Direct constrained A* using raw singleton vertex paths."""
        if len(meta_agent) != 1:
            raise ValueError("Singleton low-level search requires one agent")

        agent = next(iter(meta_agent))
        start = self.problem.starts[agent]
        goal = self.problem.goals[agent]

        # If the goal is unreachable without constraints, no timed path can reach it.
        h_start = self.problem.distances_to_goal[agent].get(start, 10**9)
        if h_start >= 10**9:
            return None, 0, "fail"

        constraint_index = self._compile_constraints(meta_agent, constraints)
        if start in constraint_index.vertex.get((0, 0), frozenset()):
            return None, 0, "fail"

        # Use the vertex and timestep together as the state while constraints apply.
        start_state = (start, 0)
        tie_breaker = itertools.count()
        open_list = [(h_start, h_start, 0, next(tie_breaker), start, 0)]
        best_g: Dict[Tuple[Vertex, int], int] = {start_state: 0}
        parent: Dict[
            Tuple[Vertex, int],
            Optional[Tuple[Vertex, int]],
        ] = {start_state: None}

        best_path: Optional[SinglePath] = None
        best_cost = 10**18
        expansions = 0

        while open_list:
            if self.problem.timed_out(time_limit):
                return None, expansions, "timeout"

            f, _h, g, _tie_breaker, vertex, time_step = heapq.heappop(open_list)
            state = (vertex, time_step)
            if g != best_g.get(state):
                continue

            # No remaining prefix can improve the incumbent once its cost is at most f.
            if best_path is not None and best_cost <= f:
                return best_path, expansions, "success"

            expansions += 1
            if vertex == goal and self._can_wait_at_goal((vertex,), time_step, constraint_index):
                return self._reconstruct_path(state, parent, timed=True), expansions, "success"

            # Switch to a finite vertex search once all relevant constraints have expired.
            if constraint_index.latest_time < time_step:
                suffix, suffix_expansions, suffix_status = self._single_agent_shortest_path_no_time(
                    agent,
                    vertex,
                    goal,
                    time_limit,
                )
                expansions += suffix_expansions

                if suffix_status == "timeout":
                    return None, expansions, "timeout"

                # Join at the current vertex without charging for an extra wait.
                if suffix is not None:
                    prefix = self._reconstruct_path(state, parent, timed=True)
                    candidate_path = prefix + suffix[1:]
                    candidate_cost = g + sum(
                        self.problem.single_agent_transition_cost(
                            agent,
                            suffix[step_index],
                            suffix[step_index + 1],
                        )
                        for step_index in range(len(suffix) - 1)
                    )

                    if candidate_cost < best_cost:
                        best_path = candidate_path
                        best_cost = candidate_cost

                # Avoid unbounded time-expanded states after the last relevant
                # temporal constraint.
                continue

            # Include waiting once, even if the graph already contains a self-loop.
            possible_targets = tuple(dict.fromkeys((vertex, *self.problem.graph.get(vertex, ()))))
            for target in possible_targets:
                if self.problem.timed_out(time_limit):
                    return None, expansions, "timeout"

                # Vertex constraints apply at arrival and edge constraints at departure.
                if target in constraint_index.vertex.get((0, time_step + 1), frozenset()):
                    continue
                if (vertex, target) in constraint_index.edge.get(
                    (0, time_step),
                    frozenset(),
                ):
                    continue

                next_state = (target, time_step + 1)
                new_g = g + self.problem.single_agent_transition_cost(
                    agent,
                    vertex,
                    target,
                )
                if new_g >= best_g.get(next_state, 10**18):
                    continue

                h = self.problem.distances_to_goal[agent].get(target, 10**9)
                if h >= 10**9:
                    continue

                # Record the improved parent before queuing the successor.
                best_g[next_state] = new_g
                parent[next_state] = state
                heapq.heappush(
                    open_list,
                    (
                        new_g + h,
                        h,
                        new_g,
                        next(tie_breaker),
                        target,
                        time_step + 1,
                    ),
                )

        if best_path is not None:
            return best_path, expansions, "success"
        return None, expansions, "fail"

    def _single_agent_shortest_path_no_time(
        self,
        agent: int,
        start: Vertex,
        goal: Vertex,
        time_limit: Optional[float] = None,
    ) -> Tuple[Optional[SinglePath], int, str]:
        """Direct single-agent A* after all temporal constraints expire.

        This mirrors optimized CBS's finite suffix search and avoids invoking
        the general recursive joint-successor generator for singleton
        meta-agents.
        """
        h_start = self.problem.distances_to_goal[agent].get(start, 10**9)
        if h_start >= 10**9:
            return None, 0, "fail"

        # In the suffix search, arrivals at the same vertex share a single best cost.
        tie_breaker = itertools.count()
        open_list = [(h_start, h_start, 0, next(tie_breaker), start)]
        best_g: Dict[Vertex, int] = {start: 0}
        parent: Dict[Vertex, Optional[Vertex]] = {start: None}
        expansions = 0

        while open_list:
            if self.problem.timed_out(time_limit):
                return None, expansions, "timeout"

            _f, _h, g, _tie_breaker, vertex = heapq.heappop(open_list)
            if g != best_g.get(vertex):
                continue

            expansions += 1
            if vertex == goal:
                return self._reconstruct_path(vertex, parent), expansions, "success"

            # Waiting is unnecessary once all temporal constraints have
            # expired: a simple shortest path to the goal is sufficient.
            for target in self.problem.graph.get(vertex, ()):
                new_g = g + self.problem.single_agent_transition_cost(
                    agent,
                    vertex,
                    target,
                )
                if new_g >= best_g.get(target, 10**18):
                    continue

                h = self.problem.distances_to_goal[agent].get(target, 10**9)
                if h >= 10**9:
                    continue

                best_g[target] = new_g
                parent[target] = vertex
                heapq.heappush(
                    open_list,
                    (new_g + h, h, new_g, next(tie_breaker), target),
                )

        return None, expansions, "fail"

    def _soc_search(
        self,
        meta_agent: MetaAgent,
        constraints: FrozenSet[Constraint],
        time_limit: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, str]:
        """Optimal constrained low-level search for standard SOC."""
        start_configuration = self.problem.start_configuration(meta_agent)
        goal_configuration = self.problem.goal_configuration(meta_agent)
        agent_count = len(meta_agent)
        all_settled_mask = (1 << agent_count) - 1

        # Reject any start that violates a vertex constraint at time zero.
        constraint_index = self._compile_constraints(meta_agent, constraints)
        for local_index, source in enumerate(start_configuration):
            if source in constraint_index.vertex.get((local_index, 0), frozenset()):
                return None, 0, "fail"

        # The initial state has time zero and no permanently settled agents.
        start_state = (start_configuration, 0, 0)
        h_start = self._soc_heuristic(meta_agent, start_configuration, 0)
        if h_start >= 10**9:
            return None, 0, "fail"

        tie_breaker = itertools.count()
        open_list = [(h_start, h_start, 0, next(tie_breaker), start_state)]
        best_g = {start_state: 0}
        parent: Dict[
            Tuple[JointConfig, int, int],
            Optional[Tuple[Tuple[JointConfig, int, int], bool]],
        ] = {start_state: None}

        best_path: Optional[JointPath] = None
        best_cost = 10**18
        expansions = 0

        try:
            while open_list:
                self.problem.check_time_limit(time_limit)

                f, _h, g, _tie_breaker, state = heapq.heappop(open_list)
                configuration, time_step, settled_mask = state
                if g != best_g.get(state):
                    continue

                # Stop when the smallest remaining f cannot improve the complete path.
                if best_path is not None and best_cost <= f:
                    return best_path, expansions, "success"

                expansions += 1

                # Every agent must be settled and able to wait through future constraints.
                if settled_mask == all_settled_mask and self._can_wait_at_goal(
                    configuration, time_step, constraint_index
                ):
                    path = self._reconstruct_soc_path(state, parent)
                    return path, expansions, "success"

                # Drop time after the constraint horizon, but retain the settlement mask.
                if constraint_index.latest_time < time_step:
                    suffix, suffix_cost, suffix_expansions, status = self._shortest_path_no_time(
                        meta_agent,
                        configuration,
                        goal_configuration,
                        time_limit,
                        settled_mask=settled_mask,
                    )
                    expansions += suffix_expansions

                    if status == "timeout":
                        return None, expansions, "timeout"

                    # Skip the shared configuration where the prefix meets the suffix.
                    if suffix is not None:
                        prefix = self._reconstruct_soc_path(state, parent)
                        candidate_path = prefix + suffix[1:]
                        candidate_cost = g + suffix_cost
                        if candidate_cost < best_cost:
                            best_path = candidate_path
                            best_cost = candidate_cost
                    continue

                # Settling agents changes only the mask. Mark these parent links as zero-time
                # updates.
                for next_settled_mask in self._settlement_masks(
                    meta_agent, configuration, settled_mask
                ):
                    next_state = (configuration, time_step, next_settled_mask)
                    if g >= best_g.get(next_state, 10**18):
                        continue

                    best_g[next_state] = g
                    parent[next_state] = (state, False)
                    h = self._soc_heuristic(meta_agent, configuration, next_settled_mask)
                    heapq.heappush(
                        open_list,
                        (g + h, h, g, next(tie_breaker), next_state),
                    )

                # Each unsettled agent contributes one unit of cost per timestep until final
                # arrival.
                step_cost = agent_count - settled_mask.bit_count()
                for next_configuration in self._joint_successors(
                    configuration,
                    constraint_index=constraint_index,
                    time_step=time_step,
                    forced_wait_mask=settled_mask,
                    time_limit=time_limit,
                ):
                    next_state = (next_configuration, time_step + 1, settled_mask)
                    new_g = g + step_cost
                    if new_g >= best_g.get(next_state, 10**18):
                        continue

                    best_g[next_state] = new_g
                    parent[next_state] = (state, True)
                    h = self._soc_heuristic(meta_agent, next_configuration, settled_mask)
                    heapq.heappush(
                        open_list,
                        (new_g + h, h, new_g, next(tie_breaker), next_state),
                    )
        except SearchTimeout:
            return None, expansions, "timeout"

        if best_path is not None:
            return best_path, expansions, "success"
        return None, expansions, "fail"

    def _soc_timeless_astar(
        self,
        meta_agent: MetaAgent,
        start_configuration: JointConfig,
        settled_mask: int,
        time_limit: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, int, str]:
        """Optimal SOC suffix search in the finite (configuration, mask) graph."""
        agent_count = len(meta_agent)
        all_settled_mask = (1 << agent_count) - 1

        h_start = self._soc_heuristic(meta_agent, start_configuration, settled_mask)
        if h_start >= 10**9:
            return None, 0, 0, "fail"

        # Only the joint configuration and settlement mask distinguish timeless states.
        start_state = (start_configuration, settled_mask)
        tie_breaker = itertools.count()
        open_list = [(h_start, h_start, 0, next(tie_breaker), start_state)]
        best_g = {start_state: 0}
        parent: Dict[
            Tuple[JointConfig, int],
            Optional[Tuple[Tuple[JointConfig, int], bool]],
        ] = {start_state: None}
        expansions = 0

        try:
            while open_list:
                self.problem.check_time_limit(time_limit)

                _f, _h, g, _tie_breaker, state = heapq.heappop(open_list)
                configuration, current_settled_mask = state
                if g != best_g.get(state):
                    continue

                expansions += 1

                if current_settled_mask == all_settled_mask:
                    path = self._reconstruct_soc_path(state, parent)
                    return path, g, expansions, "success"

                # Consider permanent settlement before generating moves that advance time.
                for next_settled_mask in self._settlement_masks(
                    meta_agent, configuration, current_settled_mask
                ):
                    next_state = (configuration, next_settled_mask)
                    if g >= best_g.get(next_state, 10**18):
                        continue

                    best_g[next_state] = g
                    parent[next_state] = (state, False)
                    h = self._soc_heuristic(meta_agent, configuration, next_settled_mask)
                    heapq.heappush(
                        open_list,
                        (g + h, h, g, next(tie_breaker), next_state),
                    )

                # Settled agents wait at zero cost while the remaining agents move or wait.
                step_cost = agent_count - current_settled_mask.bit_count()
                for next_configuration in self._joint_successors(
                    configuration,
                    forced_wait_mask=current_settled_mask,
                    time_limit=time_limit,
                ):
                    next_state = (next_configuration, current_settled_mask)
                    new_g = g + step_cost
                    if new_g >= best_g.get(next_state, 10**18):
                        continue

                    best_g[next_state] = new_g
                    parent[next_state] = (state, True)
                    h = self._soc_heuristic(meta_agent, next_configuration, current_settled_mask)
                    heapq.heappush(
                        open_list,
                        (new_g + h, h, new_g, next(tie_breaker), next_state),
                    )
        except SearchTimeout:
            return None, 0, expansions, "timeout"

        return None, 0, expansions, "fail"

    def _soc_heuristic(
        self,
        meta_agent: MetaAgent,
        configuration: JointConfig,
        settled_mask: int,
    ) -> int:
        """Estimate remaining SOC for agents not yet marked as settled."""
        agents = self.problem.ordered_agents(meta_agent)
        return sum(
            self.problem.distances_to_goal[agent].get(configuration[agent_index], 10**9)
            for agent_index, agent in enumerate(agents)
            if not (settled_mask >> agent_index) & 1
        )

    def _settlement_masks(
        self,
        meta_agent: MetaAgent,
        configuration: JointConfig,
        settled_mask: int,
    ) -> Iterator[int]:
        """Yield zero-time updates that settle agents currently at their goals.
        A settled agent is forced to wait at its goal forever. Enumerating
        nonempty subsets lets SOC choose which currently eligible agents become
        permanent goal occupants before the next time-advancing move.
        """

        # Only agents already at their goals can commit to staying there.
        goal_configuration = self.problem.goal_configuration(meta_agent)
        eligible_mask = 0
        for agent_index, vertex in enumerate(configuration):
            if vertex == goal_configuration[agent_index] and not (settled_mask >> agent_index) & 1:
                eligible_mask |= 1 << agent_index

        # Enumerate every nonempty subset of the settleable bits.
        settling_subset = eligible_mask
        while settling_subset:
            yield settled_mask | settling_subset
            settling_subset = (settling_subset - 1) & eligible_mask

    @staticmethod
    def _reconstruct_soc_path(state, parent):
        """Recover one configuration per timestep, skipping settlement-only transitions."""
        path = []

        while True:
            parent_link = parent[state]

            # The parent flag records whether this transition advanced the clock.
            if parent_link is None or parent_link[1]:
                path.append(state[0])

            if parent_link is None:
                return path[::-1]
            state = parent_link[0]

    def _joint_successors(
        self,
        configuration: JointConfig,
        constraint_index: Optional[ConstraintIndex] = None,
        time_step: Optional[int] = None,
        forced_wait_mask: int = 0,
        time_limit: Optional[float] = None,
    ) -> Iterator[JointConfig]:
        """Generate valid joint moves while pruning invalid partial moves.

        Agents are assigned one at a time. Vertex collisions, edge swaps, and
        indexed CBS constraints are checked as soon as they become decidable,
        avoiding construction of the complete Cartesian product.
        """
        problem = self.problem
        agent_count = len(configuration)
        assigned_targets: List[Optional[Vertex]] = [None] * agent_count
        reserved_targets: Set[Vertex] = set()

        # A constraint on the current state invalidates every outgoing move.
        if constraint_index is not None and time_step is not None:
            for local_index, source in enumerate(configuration):
                if source in constraint_index.vertex.get(
                    (local_index, time_step),
                    frozenset(),
                ):
                    return

        operation_count = 0

        def check_time_periodically() -> None:
            """Periodically check the time limit during recursive generation."""
            nonlocal operation_count
            operation_count += 1

            # Checking periodically avoids a costly clock call for every tiny
            # operation while still interrupting a large Cartesian expansion.
            if operation_count % 128 == 0:
                problem.check_time_limit(time_limit)

        def backtrack(local_index: int) -> Iterator[JointConfig]:
            """Assign one agent move and recursively complete the joint move."""
            check_time_periodically()
            if local_index == agent_count:
                yield tuple(assigned_targets)  # type: ignore[arg-type]
                return

            # Settled SOC agents must stay at their goals. Other agents can move or wait.
            source = configuration[local_index]
            if (forced_wait_mask >> local_index) & 1:
                possible_targets = (source,)
            else:
                possible_targets = tuple(dict.fromkeys((source, *problem.graph.get(source, ()))))

            for target in possible_targets:
                check_time_periodically()

                # Vertex conflict with an already assigned agent.
                if target in reserved_targets:
                    continue

                # Edge-swap conflict with an already assigned agent.
                has_swap = False
                for previous_index in range(local_index):
                    previous_target = assigned_targets[previous_index]
                    if (
                        previous_target == source
                        and target == configuration[previous_index]
                        and (target != source or previous_target != configuration[previous_index])
                    ):
                        has_swap = True
                        break
                if has_swap:
                    continue

                # Check the edge at departure and the destination at arrival.
                if constraint_index is not None and time_step is not None:
                    if target in constraint_index.vertex.get(
                        (local_index, time_step + 1),
                        frozenset(),
                    ):
                        continue
                    if (source, target) in constraint_index.edge.get(
                        (local_index, time_step),
                        frozenset(),
                    ):
                        continue

                # Reserve the target for this branch and release it before trying the next move.
                assigned_targets[local_index] = target
                reserved_targets.add(target)
                yield from backtrack(local_index + 1)
                reserved_targets.remove(target)
                assigned_targets[local_index] = None

        problem.check_time_limit(time_limit)
        yield from backtrack(0)

    def _compile_constraints(
        self,
        meta_agent: MetaAgent,
        constraints: FrozenSet[Constraint],
    ) -> ConstraintIndex:
        """Compile the constraints relevant to ``meta_agent`` once per low-level call."""
        index_by_agent = {
            agent: local_index for local_index, agent in enumerate(self.problem.ordered_agents(meta_agent))
        }
        vertex: Dict[Tuple[int, int], Set[Vertex]] = {}
        edge: Dict[
            Tuple[int, int],
            Set[Tuple[Vertex, Vertex]],
        ] = {}
        latest_time = -1

        # Translate global agent IDs to their positions in the joint configuration.
        for constraint in constraints:
            local_index = index_by_agent.get(constraint.agent)
            if local_index is None:
                continue

            latest_time = max(latest_time, constraint.time)
            if constraint.kind == "vertex":
                vertex.setdefault(
                    (local_index, constraint.time),
                    set(),
                ).add(constraint.source)
            elif constraint.kind == "edge":
                if constraint.target is None:
                    raise ValueError("Edge constraint is missing its target.")
                edge.setdefault(
                    (local_index, constraint.time),
                    set(),
                ).add((constraint.source, constraint.target))
            else:
                raise ValueError(f"Unknown constraint kind: {constraint.kind}")

        # Freeze each set so successor generation can reuse the index without modifying it.
        return ConstraintIndex(
            latest_time=latest_time,
            vertex={key: frozenset(values) for key, values in vertex.items()},
            edge={key: frozenset(values) for key, values in edge.items()},
        )

    @staticmethod
    def _can_wait_at_goal(
        configuration: JointConfig,
        time_step: int,
        constraint_index: ConstraintIndex,
    ) -> bool:
        """Return whether waiting forever at ``configuration`` violates no future constraint."""

        # CBS edge constraints represent non-wait traversals, so only future
        # vertex constraints can invalidate waiting forever at the current configuration.
        for (local_index, constrained_time), vertices in constraint_index.vertex.items():
            if constrained_time >= time_step and configuration[local_index] in vertices:
                return False
        return True

    @staticmethod
    def _reconstruct_path(state, parent, *, timed=False):
        """Drop the time coordinate only for timed search states."""
        path = []
        while state is not None:
            path.append(state[0] if timed else state)
            state = parent[state]

        path.reverse()
        return path


class LowLevelCache:
    """Store completed plans and suffixes for a single MAPF instance."""

    def __init__(self):
        """Create empty result tables and zero the reuse counters."""
        self.reset()

    def get_plan(self, meta_agent, constraints):
        """A miss returns None. A cached failure returns (None, "fail")."""
        cached_result = self._paths.get((meta_agent, constraints))
        if cached_result is None:
            return None

        # Return a fresh list so callers can change it without affecting later hits.
        path, status = cached_result
        return (list(path) if path is not None else None), status

    def store_plan(self, meta_agent, constraints, path, status):
        """Store a complete constrained path or a proven failure."""

        # A timeout leaves feasibility unresolved and cannot be reused as a failure.
        if status in {"success", "fail"}:
            frozen_path = tuple(path) if path is not None else None
            self._paths[meta_agent, constraints] = (frozen_path, status)

    def get_suffix(self, cache_key):
        """Return a copy of a saved suffix with its cost and status, or None on a miss."""
        self.suffix_lookups += 1
        cached_result = self._suffixes.get(cache_key)
        if cached_result is None:
            return None

        # A hit avoids the expansions performed by the original suffix search.
        path, cost, expansions, status = cached_result
        self.suffix_hits += 1
        self.suffix_expansions_saved += expansions
        return (list(path) if path is not None else None), cost, status

    def store_suffix(self, cache_key, path, cost, expansions, status):
        """Save a completed suffix and the work needed to compute it."""
        if status in {"success", "fail"}:
            frozen_path = tuple(path) if path is not None else None
            self._suffixes[cache_key] = (frozen_path, cost, expansions, status)

    def reset(self):
        """Clear both tables and all suffix statistics before a new solve."""
        self._paths = {}
        self._suffixes = {}
        self.suffix_lookups = self.suffix_hits = self.suffix_expansions_saved = 0

    def stats(self):
        """Return the entry counts and cumulative suffix reuse statistics."""
        return {
            "low_level_cache_entries": len(self._paths),
            "timeless_suffix_calls": self.suffix_lookups,
            "timeless_suffix_cache_hits": self.suffix_hits,
            "timeless_suffix_cache_misses": self.suffix_lookups - self.suffix_hits,
            "timeless_suffix_cache_entries": len(self._suffixes),
            "timeless_suffix_expansions_saved": self.suffix_expansions_saved,
        }


@dataclass(frozen=True)
class ConstraintIndex:
    """Constraints relevant to one meta-agent, indexed by local agent and time."""

    latest_time: int
    vertex: Dict[Tuple[int, int], FrozenSet[Vertex]]
    edge: Dict[Tuple[int, int], FrozenSet[Tuple[Vertex, Vertex]]]
