from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Hashable, List, Optional, Tuple

import heapq
import itertools
import time


Vertex = Hashable
MetaAgent = FrozenSet[int]
JointConfig = Tuple[Vertex, ...]
JointPath = List[JointConfig]


@dataclass(frozen=True)
class Constraint:
    kind: str          # "vertex" or "edge"
    agent: int
    time: int
    u: Vertex          # vertex for vertex constraints; source for edge constraints
    v: Optional[Vertex] = None  # target for edge constraints

    @staticmethod
    def vertex(agent: int, v: Vertex, t: int) -> "Constraint":
        return Constraint(kind="vertex", agent=agent, time=t, u=v)

    @staticmethod
    def edge(agent: int, u: Vertex, v: Vertex, t: int) -> "Constraint":
        return Constraint(kind="edge", agent=agent, time=t, u=u, v=v)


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
    M: FrozenSet[MetaAgent]
    C: FrozenSet[Constraint]
    Pi: Dict[MetaAgent, JointPath]
    cost: int
    m_new: Optional[MetaAgent] = None


class CBSStar:
    """
    Complete CBS with loop-based meta-agent merging.

    The algorithm extends CBS by detecting repeated joint configurations
    involving the most recently replanned meta-agent. When such a loop is
    detected, the involved meta-agents are merged and replanned jointly.
    """

    def __init__(
        self,
        graph: Dict[Vertex, List[Vertex]],
        starts: Dict[int, Vertex],
        goals: Dict[int, Vertex],
        objective: str = "SOC",
        max_runtime_sec: Optional[float] = None,
    ):
        self.graph = {v: list(nbrs) for v, nbrs in graph.items()}
        self.starts = dict(starts)
        self.goals = dict(goals)
        self.agents = tuple(sorted(starts.keys()))
        self.objective = objective
        self.max_runtime_sec = max_runtime_sec

        self.vertices = set(self.graph.keys())
        for neighbors in self.graph.values():
            self.vertices.update(neighbors)

        for v in self.vertices:
            self.graph.setdefault(v, [])

        self.reverse_graph = self._build_reverse_graph()
        self.dist_to_goal = {
            a: self._compute_distances_to_goal(self.goals[a])
            for a in self.agents
        }
        self._timed_out = False

    def timed_out(self, deadline: Optional[float]) -> bool:
        return deadline is not None and time.perf_counter() >= deadline

    def _build_reverse_graph(self) -> Dict[Vertex, List[Vertex]]:
        reverse = {v: [] for v in self.vertices}

        for u, nbrs in self.graph.items():
            for v in nbrs:
                reverse.setdefault(v, []).append(u)

        return reverse

    def _compute_distances_to_goal(self, goal: Vertex) -> Dict[Vertex, int]:
        """
        Compute shortest-path distances from every reachable vertex to the given
        goal vertex by running BFS backward from the goal.
        """
        dist = {goal: 0}
        q = deque([goal])

        while q:
            v = q.popleft()

            for u in self.reverse_graph.get(v, []):
                if u not in dist:
                    dist[u] = dist[v] + 1
                    q.append(u)

        return dist

    def _agents_of(self, m: MetaAgent) -> Tuple[int, ...]:
        return tuple(sorted(m))

    def _q_start(self, m: MetaAgent) -> JointConfig:
        return tuple(self.starts[a] for a in self._agents_of(m))

    def _q_goal(self, m: MetaAgent) -> JointConfig:
        return tuple(self.goals[a] for a in self._agents_of(m))

    def _loc_meta(self, path: JointPath, t: int) -> JointConfig:
        return path[t] if t < len(path) else path[-1]

    def _loc_agent(
        self,
        Pi: Dict[MetaAgent, JointPath],
        M: FrozenSet[MetaAgent],
        a: int,
        t: int,
    ) -> Vertex:
        for m in M:
            if a in m:
                idx = self._agents_of(m).index(a)
                return self._loc_meta(Pi[m], t)[idx]

        raise KeyError(a)

    def _max_final_time(self, Pi: Dict[MetaAgent, JointPath]) -> int:
        return max((len(p) - 1 for p in Pi.values()), default=0)

    def delta(self, m: MetaAgent, q: JointConfig, q_next: JointConfig) -> int:
        if self.objective == "makespan":
            return 1

        if self.objective != "SOC":
            raise ValueError(f"Unknown objective: {self.objective}")

        q_goal = self._q_goal(m)

        return sum(
            0 if q[i] == q_goal[i] and q_next[i] == q_goal[i] else 1
            for i in range(len(q))
        )

    def path_cost(self, m: MetaAgent, path: JointPath) -> int:
        return sum(
            self.delta(m, path[i], path[i + 1])
            for i in range(len(path) - 1)
        )

    def solution_cost(self, Pi: Dict[MetaAgent, JointPath]) -> int:
        if not Pi:
            return 0
        
        if self.objective == "SOC":
            return sum(self.path_cost(m, p) for m, p in Pi.items())

        if self.objective == "makespan":
            return max(len(p) - 1 for p in Pi.values())

        raise ValueError(f"Unknown objective: {self.objective}")

    def heuristic(self, m: MetaAgent, q: JointConfig) -> int:
        agents = self._agents_of(m)

        if self.objective == "SOC":
            return sum(
                self.dist_to_goal[a].get(q[i], 10**9)
                for i, a in enumerate(agents)
            )

        if self.objective == "makespan":
            return max(
                self.dist_to_goal[a].get(q[i], 10**9)
                for i, a in enumerate(agents)
            )

        raise ValueError(f"Unknown objective: {self.objective}")

    def successors(self, q: JointConfig):
        choices = [[v] + list(self.graph.get(v, [])) for v in q]

        for q_next in itertools.product(*choices):
            yield tuple(q_next)

    def has_internal_conflict(
        self,
        q: JointConfig,
        q_next: JointConfig,
    ) -> bool:
        # Vertex conflict inside the meta-agent.
        if len(set(q_next)) < len(q_next):
            return True

        # Edge-swap conflict inside the meta-agent.
        for i in range(len(q)):
            for j in range(i + 1, len(q)):
                if q[i] == q_next[j] and q[j] == q_next[i]:
                    if q[i] != q_next[i] or q[j] != q_next[j]:
                        return True

        return False

    def violates_constraints(
        self,
        m: MetaAgent,
        q: JointConfig,
        q_next: JointConfig,
        t: int,
        C: FrozenSet[Constraint],
    ) -> bool:
        agents = self._agents_of(m)
        agent_to_idx = {a: i for i, a in enumerate(agents)}

        for c in C:
            if c.agent not in agent_to_idx:
                continue

            i = agent_to_idx[c.agent]

            if c.kind == "vertex":
                # Agent is forbidden from being at c.u at time c.time.
                if c.time == t and q[i] == c.u:
                    return True

                if c.time == t + 1 and q_next[i] == c.u:
                    return True

            elif c.kind == "edge":
                # Agent is forbidden from traversing c.u -> c.v between
                # c.time and c.time+1.
                if c.time == t and q[i] == c.u and q_next[i] == c.v:
                    return True

            else:
                raise ValueError(f"Unknown constraint kind: {c.kind}")

        return False

    def safe_terminal(
        self,
        m: MetaAgent,
        q: JointConfig,
        t: int,
        C: FrozenSet[Constraint],
    ) -> bool:
        """
        Return True iff the meta-agent can remain in joint configuration q
        forever from time t onward.

        Since wait actions are not encoded as self-edge constraints, only future
        vertex constraints can invalidate terminal waiting.
        """
        agents = self._agents_of(m)
        agent_to_idx = {a: i for i, a in enumerate(agents)}

        for c in C:
            if c.agent not in agent_to_idx or c.time < t:
                continue

            i = agent_to_idx[c.agent]

            # Future vertex constraint: agent cannot remain at its terminal
            # location.
            if c.kind == "vertex" and q[i] == c.u:
                return False

        return True

    def has_future_constraint(
        self,
        m: MetaAgent,
        t: int,
        C: FrozenSet[Constraint],
    ) -> bool:
        return any(c.agent in m and c.time >= t for c in C)

    def shortest_path_no_time(
        self,
        m: MetaAgent,
        q_start: JointConfig,
        q_goal: JointConfig,
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, str]:
        """
        Shortest path in the timeless joint configuration graph.

        Returns:
            path, expansions, status

        where status is one of:
            "success", "fail", "timeout"
        """
        counter = itertools.count()
        OPEN = []
        heapq.heappush(OPEN, (0, next(counter), q_start))

        best = {q_start: 0}
        parent = {q_start: None}

        expansions = 0

        while OPEN:
            if self.timed_out(deadline):
                return None, expansions, "timeout"

            g, _idx, q = heapq.heappop(OPEN)

            # Skip stale heap entries.
            if g > best.get(q, 10**18):
                continue

            expansions += 1

            if q == q_goal:
                path = []
                cur = q

                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]

                path.reverse()
                return path, expansions, "success"

            for q_next in self.successors(q):
                if self.has_internal_conflict(q, q_next):
                    continue

                ng = g + self.delta(m, q, q_next)

                if ng < best.get(q_next, 10**18):
                    best[q_next] = ng
                    parent[q_next] = q
                    heapq.heappush(OPEN, (ng, next(counter), q_next))

        return None, expansions, "fail"

    def low_level_search(
        self,
        m: MetaAgent,
        C: FrozenSet[Constraint],
        deadline: Optional[float] = None,
    ) -> Tuple[Optional[JointPath], int, str]:
        """
        Constrained time-expanded A* for one meta-agent, with a timeless suffix
        computation once no future constraints can affect the meta-agent.

        Returns:
            path, expansions, status

        where status is one of:
            "success", "fail", "timeout"
        """
        q_start = self._q_start(m)
        q_goal = self._q_goal(m)

        if self.heuristic(m, q_start) >= 10**9:
            return None, 0, "fail"

        counter = itertools.count()
        OPEN = []

        state = {}
        parent = {}
        gval = {}

        node_id = next(counter)
        state[node_id] = (q_start, 0)
        parent[node_id] = None
        gval[node_id] = 0

        heapq.heappush(OPEN, (self.heuristic(m, q_start), node_id))

        CLOSED = {}
        pi_best = None
        c_best = 10**18

        expansions = 0

        def reconstruct(nid: int) -> JointPath:
            path = []

            while nid is not None:
                q, _t = state[nid]
                path.append(q)
                nid = parent[nid]

            path.reverse()
            return path

        while OPEN:
            if self.timed_out(deadline):
                return None, expansions, "timeout"

            f, nid = heapq.heappop(OPEN)
            q, t = state[nid]
            g = gval[nid]

            if pi_best is not None and c_best <= f:
                return pi_best, expansions, "success"

            if (q, t) in CLOSED and CLOSED[(q, t)] <= g:
                continue

            CLOSED[(q, t)] = g
            expansions += 1

            if q == q_goal and self.safe_terminal(m, q, t, C):
                return reconstruct(nid), expansions, "success"

            if not self.has_future_constraint(m, t, C):
                rho, suffix_expansions, suffix_status = self.shortest_path_no_time(
                    m,
                    q,
                    q_goal,
                    deadline,
                )
                expansions += suffix_expansions

                if suffix_status == "timeout":
                    return None, expansions, "timeout"

                if rho is not None:
                    prefix = reconstruct(nid)

                    # rho starts at q, which is already the last configuration
                    # of prefix. Drop rho[0] to avoid duplicating q.
                    pi = prefix + rho[1:]

                    # g is the prefix cost up to q; path_cost(m, rho) is the
                    # additional suffix cost from q to the goal.
                    c = g + self.path_cost(m, rho)

                    if c < c_best:
                        pi_best = pi
                        c_best = c

                continue

            for q_next in self.successors(q):
                if self.has_internal_conflict(q, q_next):
                    continue

                if self.violates_constraints(m, q, q_next, t, C):
                    continue

                nid_next = next(counter)
                state[nid_next] = (q_next, t + 1)
                parent[nid_next] = nid
                gval[nid_next] = g + self.delta(m, q, q_next)

                f_next = gval[nid_next] + self.heuristic(m, q_next)
                heapq.heappush(OPEN, (f_next, nid_next))

        if pi_best is not None:
            return pi_best, expansions, "success"

        return None, expansions, "fail"

    def find_first_conflict(
        self,
        Pi: Dict[MetaAgent, JointPath],
        M: FrozenSet[MetaAgent],
    ) -> Optional[Conflict]:
        T = self._max_final_time(Pi)

        for t in range(T + 1):
            # Vertex conflicts.
            for a1, a2 in itertools.combinations(self.agents, 2):
                p1 = self._loc_agent(Pi, M, a1, t)
                p2 = self._loc_agent(Pi, M, a2, t)

                if p1 == p2:
                    return Conflict(
                        kind="vertex",
                        a1=a1,
                        a2=a2,
                        time=t,
                        vertex=p1,
                    )

            # Edge-swap conflicts.
            if t < T:
                for a1, a2 in itertools.combinations(self.agents, 2):
                    p1 = self._loc_agent(Pi, M, a1, t)
                    p2 = self._loc_agent(Pi, M, a2, t)

                    p1_next = self._loc_agent(Pi, M, a1, t + 1)
                    p2_next = self._loc_agent(Pi, M, a2, t + 1)

                    if (
                        p1 == p2_next
                        and p2 == p1_next
                        and p1 != p1_next
                        and p2 != p2_next
                    ):
                        return Conflict(
                            kind="edge",
                            a1=a1,
                            a2=a2,
                            time=t,
                            u1=p1,
                            v1=p1_next,
                            u2=p2,
                            v2=p2_next,
                        )

        return None

    def constraint_from_conflict(
        self,
        chi: Conflict,
        a: int,
    ) -> Constraint:
        if chi.kind == "vertex":
            return Constraint.vertex(a, chi.vertex, chi.time)

        if chi.kind == "edge":
            if a == chi.a1:
                return Constraint.edge(a, chi.u1, chi.v1, chi.time)

            if a == chi.a2:
                return Constraint.edge(a, chi.u2, chi.v2, chi.time)

        raise ValueError("Agent is not involved in the conflict.")

    def _terminal_waiting_prefix(
        self,
        Pi: Dict[MetaAgent, JointPath],
        M: FrozenSet[MetaAgent],
        T: int,
    ) -> Dict[MetaAgent, List[int]]:
        """
        For each meta-agent m, create a prefix array pref such that
        pref[t+1] - pref[t] is 1 iff m is not at its joint goal at time t.
        """
        prefix = {}

        for m in M:
            q_goal = self._q_goal(m)
            pref = [0]

            for t in range(T + 1):
                non_goal = int(self._loc_meta(Pi[m], t) != q_goal)
                pref.append(pref[-1] + non_goal)

            prefix[m] = pref

        return prefix

    def _is_terminal_waiting(
        self,
        terminal_prefix: Dict[MetaAgent, List[int]],
        m: MetaAgent,
        t1: int,
        t2: int,
    ) -> bool:
        """
        Return True iff meta-agent m is at its joint goal throughout [t1, t2].
        """
        return terminal_prefix[m][t2 + 1] - terminal_prefix[m][t1] == 0

    def detect_joint_loop(
        self,
        Pi: Dict[MetaAgent, JointPath],
        M: FrozenSet[MetaAgent],
        m_new: MetaAgent,
    ) -> FrozenSet[MetaAgent]:
        T = self._max_final_time(Pi)
        terminal_prefix = self._terminal_waiting_prefix(Pi, M, T)

        for t1 in range(T):
            for t2 in range(t1 + 1, T + 1):
                # The loop must involve the newly replanned meta-agent
                if self._loc_meta(Pi[m_new], t1) != self._loc_meta(Pi[m_new], t2):
                    continue

                # Include all meta-agents whose joint locations repeat
                S = {m_new}

                for m in M:
                    if m == m_new:
                        continue

                    if self._loc_meta(Pi[m], t1) != self._loc_meta(Pi[m], t2):
                        continue

                    S.add(m)

                if len(S) < 2:
                    continue

                # Ignore the trivial case where the entire repeated
                # configuration is just terminal waiting
                all_terminal_waiting = all(
                    self._is_terminal_waiting(terminal_prefix, m, t1, t2)
                    for m in S
                )

                if all_terminal_waiting:
                    continue

                return frozenset(S)

        return frozenset()

    def solve(self, verbose: bool = False):
        """Run CBS-Star and return ``(solution, statistics)``.

        Expansion counters are reported at two distinct search levels:

        ``ct_expansions``
            Number of high-level constraint-tree nodes popped from OPEN.

        ``low_level_expansions``
            Number of states expanded by all low-level searches, including
            root planning, conflict-driven replanning, and merged-agent
            replanning.

        ``total_expansions``
            The sum of the two counters above.  This is useful as a rough count
            of all search nodes expanded by CBS-Star, but the separate
            counters should still be reported because a CT-node expansion and
            a low-level state expansion have different costs.
        """
        deadline = (
            time.perf_counter() + self.max_runtime_sec
            if self.max_runtime_sec is not None
            else None
        )

        root_M = frozenset(frozenset([a]) for a in self.agents)
        root_C = frozenset()
        root_Pi = {}

        # High-level statistics.
        ct_expansions = 0
        generated = 0
        merges = 0
        merge_replan_successes = 0
        merge_replan_failures = 0
        merge_sizes: List[int] = []
        max_meta_agent_size = max((len(m) for m in root_M), default=0)

        # Low-level statistics.  Keep both totals and a phase breakdown so that
        # expensive merged-agent searches are not hidden behind a small CT
        # expansion count.
        low_level_calls = 0
        low_level_expansions = 0
        low_level_time_sec = 0.0

        root_low_level_calls = 0
        root_low_level_expansions = 0
        root_low_level_time_sec = 0.0

        conflict_low_level_calls = 0
        conflict_low_level_expansions = 0
        conflict_low_level_time_sec = 0.0

        merge_low_level_calls = 0
        merge_low_level_expansions = 0
        merge_low_level_time_sec = 0.0

        log = []

        def run_low_level(
            m: MetaAgent,
            C: FrozenSet[Constraint],
            phase: str,
        ) -> Tuple[Optional[JointPath], int, str]:
            """Run and instrument one low-level search."""
            nonlocal low_level_calls
            nonlocal low_level_expansions
            nonlocal low_level_time_sec
            nonlocal root_low_level_calls
            nonlocal root_low_level_expansions
            nonlocal root_low_level_time_sec
            nonlocal conflict_low_level_calls
            nonlocal conflict_low_level_expansions
            nonlocal conflict_low_level_time_sec
            nonlocal merge_low_level_calls
            nonlocal merge_low_level_expansions
            nonlocal merge_low_level_time_sec

            t0 = time.perf_counter()
            path, expansions, status = self.low_level_search(m, C, deadline)
            elapsed = time.perf_counter() - t0

            low_level_calls += 1
            low_level_expansions += expansions
            low_level_time_sec += elapsed

            if phase == "root":
                root_low_level_calls += 1
                root_low_level_expansions += expansions
                root_low_level_time_sec += elapsed
            elif phase == "conflict":
                conflict_low_level_calls += 1
                conflict_low_level_expansions += expansions
                conflict_low_level_time_sec += elapsed
            elif phase == "merge":
                merge_low_level_calls += 1
                merge_low_level_expansions += expansions
                merge_low_level_time_sec += elapsed
            else:
                raise ValueError(f"Unknown low-level phase: {phase}")

            return path, expansions, status

        def make_info(status: str) -> Dict[str, object]:
            """Build one consistent statistics dictionary for every exit."""
            return {
                "status": status,
                # High-level work.
                "ct_expansions": ct_expansions,
                "high_level_expansions": ct_expansions,
                "generated": generated,
                "merges": merges,
                "merge_replan_successes": merge_replan_successes,
                "merge_replan_failures": merge_replan_failures,
                "merge_sizes": list(merge_sizes),
                "max_meta_agent_size": max_meta_agent_size,
                # Low-level work.
                "low_level_calls": low_level_calls,
                "low_level_expansions": low_level_expansions,
                "low_level_time_sec": low_level_time_sec,
                "root_low_level_calls": root_low_level_calls,
                "root_low_level_expansions": root_low_level_expansions,
                "root_low_level_time_sec": root_low_level_time_sec,
                "conflict_low_level_calls": conflict_low_level_calls,
                "conflict_low_level_expansions": conflict_low_level_expansions,
                "conflict_low_level_time_sec": conflict_low_level_time_sec,
                "merge_low_level_calls": merge_low_level_calls,
                "merge_low_level_expansions": merge_low_level_expansions,
                "merge_low_level_time_sec": merge_low_level_time_sec,
                # A convenient aggregate.  Keep the components as the primary
                # values because the two expansion types are not equally costly.
                "total_expansions": ct_expansions + low_level_expansions,
                "log": log,
            }

        # Root node: plan each singleton meta-agent independently.
        for m in root_M:
            if self.timed_out(deadline):
                return None, make_info("timeout")

            path, _expansions, status = run_low_level(m, root_C, "root")

            if status == "timeout":
                return None, make_info("timeout")

            if path is None:
                return None, make_info("no_solution_at_root")

            root_Pi[m] = path

        root = CTNode(
            M=root_M,
            C=root_C,
            Pi=root_Pi,
            cost=self.solution_cost(root_Pi),
            m_new=None,
        )

        OPEN = []
        counter = itertools.count()
        heapq.heappush(OPEN, (root.cost, next(counter), root))
        generated = 1

        while OPEN:
            if self.timed_out(deadline):
                return None, make_info("timeout")

            _cost, _idx, N = heapq.heappop(OPEN)
            ct_expansions += 1

            if verbose:
                log.append(
                    f"Pop CT node {ct_expansions}: "
                    f"cost={N.cost}, M={[sorted(m) for m in N.M]}, |C|={len(N.C)}"
                )

            # Loop detection and merging.
            if N.m_new is not None:
                S = self.detect_joint_loop(N.Pi, N.M, N.m_new)
            else:
                S = frozenset()

            if S:
                merges += 1
                merged = frozenset().union(*S)
                merge_sizes.append(len(merged))
                max_meta_agent_size = max(max_meta_agent_size, len(merged))

                new_M = frozenset((N.M - S) | {merged})
                new_Pi = dict(N.Pi)

                for m in S:
                    new_Pi.pop(m, None)

                new_path, _expansions, status = run_low_level(
                    merged,
                    N.C,
                    "merge",
                )

                if status == "timeout":
                    return None, make_info("timeout")

                if verbose:
                    log.append(
                        f"  loop detected among {[sorted(m) for m in S]}; "
                        f"merge -> {sorted(merged)}; "
                        f"replan={'ok' if new_path is not None else 'fail'}"
                    )

                if new_path is not None:
                    merge_replan_successes += 1
                    new_Pi[merged] = new_path

                    child = CTNode(
                        M=new_M,
                        C=N.C,
                        Pi=new_Pi,
                        cost=self.solution_cost(new_Pi),
                        m_new=merged,
                    )

                    heapq.heappush(OPEN, (child.cost, next(counter), child))
                    generated += 1
                else:
                    merge_replan_failures += 1

                    # A constrained merge failure prunes only this CT branch.
                    # If the same merged meta-agent is infeasible without any
                    # CBS constraints, however, the complete instance is unsolvable.
                    relevant_constraints = frozenset(
                        c for c in N.C if c.agent in merged
                    )

                    if not relevant_constraints:
                        if verbose:
                            log.append(
                                f"  merged meta-agent {sorted(merged)} is "
                                "infeasible without relevant CBS constraints"
                            )

                        info = make_info("no_solution")
                        info["optimal"] = True
                        return None, info

                    unconstrained_path, _expansions, certificate_status = (
                        run_low_level(merged, frozenset(),  "merge")
                    )

                    if certificate_status == "timeout":
                        return None, make_info("timeout")

                    if unconstrained_path is None:
                        if verbose:
                            log.append(
                                f"  merged meta-agent {sorted(merged)} is "
                                "infeasible without CBS constraints"
                            )

                        info = make_info("no_solution")
                        info["optimal"] = True
                        return None, info

                # Whether replanning succeeds or the current branch is pruned,
                # this CT node is done.
                continue

            # Ordinary CBS conflict resolution.
            chi = self.find_first_conflict(N.Pi, N.M)

            if chi is None:
                info = make_info("solution")
                info["final_cost"] = N.cost
                info["optimal"] = True
                return N.Pi, info

            if verbose:
                log.append(f"  conflict: {chi}")

            for a in (chi.a1, chi.a2):
                if self.timed_out(deadline):
                    return None, make_info("timeout")

                c = self.constraint_from_conflict(chi, a)

                if c in N.C:
                    continue

                child_C = frozenset(set(N.C) | {c})
                child_M = N.M
                child_Pi = dict(N.Pi)

                m_a = next(m for m in child_M if a in m)
                child_Pi.pop(m_a, None)

                new_path, _expansions, status = run_low_level(
                    m_a,
                    child_C,
                    "conflict",
                )

                if status == "timeout":
                    return None, make_info("timeout")

                if verbose:
                    log.append(
                        f"    add {c}; replan m={sorted(m_a)} -> "
                        f"{'ok' if new_path is not None else 'fail'}"
                    )

                if new_path is None:
                    continue

                child_Pi[m_a] = new_path

                child = CTNode(
                    M=child_M,
                    C=child_C,
                    Pi=child_Pi,
                    cost=self.solution_cost(child_Pi),
                    m_new=m_a,
                )

                heapq.heappush(OPEN, (child.cost, next(counter), child))
                generated += 1

        info = make_info("no_solution")
        info["optimal"] = True
        return None, info