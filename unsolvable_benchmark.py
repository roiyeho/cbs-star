from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from cbs_optimized import CBS
#from cbs_star_optimized import CBSStar
from cbs_star_optimized_lazy_loop_detection_nonterminal_fast import CBSStar
from mapf_algos.lacam import LaCAM
from mapf_algos.epea_star import EPEAStar
from mapf_algos.odrm_star import ODrMStar

Vertex = Tuple[int, int]

UNSOLVABLE_CLASSES = [
    "corridor_swap", 
    "corridor_order_reversal", 
    "cycle_non_rotation", 
    "localized_cycle_unsat", 
    "cycle_leaf_direct_swap", 
    "star_leaf_permutation"

    #"cycle_leaf_cross_exchange", 
    #"bridge_connected_cycle_exchange",
    #"partially_occupied_cycle_transposition",
    #"cycle_pair_cross_exchange",
    #"localized_large_cycle_non_rotation",
    #"bridge_connected_rotating_distractors"
]


# ============================================================
# Basic grid helpers
# ============================================================

def all_cells(width: int, height: int) -> Set[Vertex]:
    return {(x, y) for x in range(width) for y in range(height)}


def neighbors4(v: Vertex) -> List[Vertex]:
    x, y = v
    return [
        (x + 1, y),
        (x - 1, y),
        (x, y + 1),
        (x, y - 1),
    ]


def in_bounds(v: Vertex, width: int, height: int) -> bool:
    x, y = v
    return 0 <= x < width and 0 <= y < height


def grid_graph(
    width: int,
    height: int,
    obstacles: Set[Vertex],
) -> Dict[Vertex, List[Vertex]]:
    graph: Dict[Vertex, List[Vertex]] = {}

    for x in range(width):
        for y in range(height):
            v = (x, y)

            if v in obstacles:
                continue

            graph[v] = []

            for u in neighbors4(v):
                if in_bounds(u, width, height) and u not in obstacles:
                    graph[v].append(u)

    return graph


def reachable(
    graph: Dict[Vertex, List[Vertex]],
    start: Vertex,
    goal: Vertex,
) -> bool:
    if start == goal:
        return True

    if start not in graph or goal not in graph:
        return False

    q = deque([start])
    seen = {start}

    while q:
        v = q.popleft()

        for u in graph[v]:
            if u in seen:
                continue

            if u == goal:
                return True

            seen.add(u)
            q.append(u)

    return False


def validate_instance(instance: dict) -> None:
    width = instance["width"]
    height = instance["height"]
    obstacles = {tuple(v) for v in instance["obstacles"]}

    starts = {
        int(a): tuple(v)
        for a, v in instance["starts"].items()
    }

    goals = {
        int(a): tuple(v)
        for a, v in instance["goals"].items()
    }

    if len(starts) != instance["num_agents"]:
        raise ValueError(f"{instance['id']}: number of starts does not match num_agents")

    if len(goals) != instance["num_agents"]:
        raise ValueError(f"{instance['id']}: number of goals does not match num_agents")

    if len(set(starts.values())) != len(starts):
        raise ValueError(f"{instance['id']}: duplicate start locations")

    if len(set(goals.values())) != len(goals):
        raise ValueError(f"{instance['id']}: duplicate goal locations")

    free = all_cells(width, height) - obstacles

    for a in starts:
        if starts[a] not in free:
            raise ValueError(f"{instance['id']}: start of agent {a} is not free")

        if goals[a] not in free:
            raise ValueError(f"{instance['id']}: goal of agent {a} is not free")

    graph = grid_graph(width, height, obstacles)

    for a in starts:
        if not reachable(graph, starts[a], goals[a]):
            raise ValueError(
                f"{instance['id']}: agent {a} cannot individually reach its goal"
            )


def make_instance_dict(
    instance_id: str,
    cls_name: str,
    width: int,
    height: int,
    free: Set[Vertex],
    starts: Dict[int, Vertex],
    goals: Dict[int, Vertex],
    rep: int,
    seed: int,
    core_agents: Optional[List[int]] = None,
) -> dict:
    obstacles = all_cells(width, height) - free

    instance = {
        "id": instance_id,
        "label": "unsolvable",
        "unsolvable_class": cls_name,
        "width": width,
        "height": height,
        "num_agents": len(starts),
        "core_agents": core_agents if core_agents is not None else sorted(starts),
        "rep": rep,
        "seed": seed,
        "obstacles": sorted(list(obstacles)),
        "starts": {str(a): list(starts[a]) for a in sorted(starts)},
        "goals": {str(a): list(goals[a]) for a in sorted(goals)},
    }

    validate_instance(instance)
    return instance


# ============================================================
# Random transformations
# ============================================================

def transform_vertex(
    v: Vertex,
    width: int,
    height: int,
    transform_id: int,
) -> Vertex:
    x, y = v

    if width != height:
        return v

    n = width

    if transform_id == 0:
        return x, y
    if transform_id == 1:
        return n - 1 - x, y
    if transform_id == 2:
        return x, n - 1 - y
    if transform_id == 3:
        return n - 1 - x, n - 1 - y
    if transform_id == 4:
        return y, x
    if transform_id == 5:
        return n - 1 - y, x
    if transform_id == 6:
        return y, n - 1 - x
    if transform_id == 7:
        return n - 1 - y, n - 1 - x

    raise ValueError(transform_id)


def apply_random_transform(
    width: int,
    height: int,
    free: Set[Vertex],
    starts: Dict[int, Vertex],
    goals: Dict[int, Vertex],
    rng: random.Random,
) -> Tuple[Set[Vertex], Dict[int, Vertex], Dict[int, Vertex]]:
    if width != height:
        return free, starts, goals

    tid = rng.randrange(8)

    free_t = {
        transform_vertex(v, width, height, tid)
        for v in free
    }

    starts_t = {
        a: transform_vertex(v, width, height, tid)
        for a, v in starts.items()
    }

    goals_t = {
        a: transform_vertex(v, width, height, tid)
        for a, v in goals.items()
    }

    return free_t, starts_t, goals_t


# ============================================================
# Bystanders
# ============================================================

def add_isolated_bystanders(
    width: int,
    height: int,
    free: Set[Vertex],
    starts: Dict[int, Vertex],
    goals: Dict[int, Vertex],
    next_agent: int,
    count: int,
    rng: random.Random,
) -> Tuple[Set[Vertex], Dict[int, Vertex], Dict[int, Vertex], List[int]]:
    """
    Add stationary bystander agents in isolated singleton components.

    Each bystander has start == goal. To keep bystanders isolated, each chosen
    cell must not be adjacent to any existing free cell, and bystanders must not
    be adjacent to each other.

    We use a checkerboard parity class to guarantee that no two selected
    bystander cells are 4-neighbor adjacent.
    """
    if count == 0:
        return free, starts, goals, []

    # Cells that cannot be used: existing free cells and their 4-neighbors.
    forbidden = set(free)

    for v in list(free):
        for u in neighbors4(v):
            if in_bounds(u, width, height):
                forbidden.add(u)

    available = list(all_cells(width, height) - forbidden)

    # Same-parity cells are never 4-neighbor adjacent.
    parity_0 = [v for v in available if (v[0] + v[1]) % 2 == 0]
    parity_1 = [v for v in available if (v[0] + v[1]) % 2 == 1]

    # Use the larger parity class.
    candidates = parity_0 if len(parity_0) >= len(parity_1) else parity_1
    rng.shuffle(candidates)

    if len(candidates) < count:
        raise ValueError(
            f"Could not place {count} isolated bystanders on a "
            f"{width}x{height} grid. Maximum available with the current "
            f"core structure is {len(candidates)}. Consider reducing k, "
            f"using a larger grid, or allowing non-isolated bystanders."
        )

    bystanders: List[int] = []

    for cell in candidates[:count]:
        a = next_agent
        next_agent += 1

        free.add(cell)
        starts[a] = cell
        goals[a] = cell
        bystanders.append(a)

    return free, starts, goals, bystanders


# ============================================================
# Corridor/path construction
# ============================================================

def snake_corridor(width: int, height: int) -> List[Vertex]:
    """
    Construct a long one-cell-wide corridor inside the grid.

    It uses every other row to avoid side-adjacencies between different
    horizontal corridor segments.
    """
    rows = list(range(1, height, 2))

    if not rows:
        raise ValueError("Grid height too small for snake corridor")

    path: List[Vertex] = []
    direction = 1

    for idx, y in enumerate(rows):
        if direction == 1:
            xs = list(range(width))
        else:
            xs = list(range(width - 1, -1, -1))

        for x in xs:
            path.append((x, y))

        if idx + 1 < len(rows):
            next_y = rows[idx + 1]
            connector_x = xs[-1]

            for yy in range(y + 1, next_y):
                path.append((connector_x, yy))

        direction *= -1

    return path


# ============================================================
# Unsolvable instance generators
# ============================================================

def make_corridor_swap(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """
    Two core agents swap across a fixed one-cell-wide corridor.

    Here, k is the total number of agents: agents 1 and 2 form the
    unsolvable swap core, and agents 3,...,k are stationary isolated
    distractors with start == goal.
    """
    if k < 2:
        raise ValueError("corridor_swap requires k >= 2")

    corridor_len = 5
    y = height // 2
    x0 = rng.randint(0, width - corridor_len)

    corridor = [(x0 + i, y) for i in range(corridor_len)]
    free = set(corridor)

    starts = {
        1: corridor[0],
        2: corridor[-1],
    }

    goals = {
        1: corridor[-1],
        2: corridor[0],
    }

    core_agents = [1, 2]

    if k > 2:
        free, starts, goals, _ = add_isolated_bystanders(
            width=width,
            height=height,
            free=free,
            starts=starts,
            goals=goals,
            next_agent=3,
            count=k - 2,
            rng=rng,
        )

    free, starts, goals = apply_random_transform(
        width,
        height,
        free,
        starts,
        goals,
        rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="corridor_swap",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )


def make_corridor_order_reversal(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """
    k agents lie on a one-cell-wide path, and their goal order is reversed.
    """
    path = snake_corridor(width, height)
    corridor_len = k + 5

    if corridor_len > len(path):
        raise ValueError(
            f"corridor_order_reversal with k={k} requires corridor length "
            f"{corridor_len}, but only {len(path)} cells are available"
        )

    start_idx = rng.randint(0, len(path) - corridor_len)
    corridor = path[start_idx:start_idx + corridor_len]

    free = set(corridor)

    start_cells = corridor[:k]
    goal_cells = list(reversed(start_cells))

    starts = {
        a + 1: start_cells[a]
        for a in range(k)
    }

    goals = {
        a + 1: goal_cells[a]
        for a in range(k)
    }

    core_agents = list(range(1, k + 1))

    free, starts, goals = apply_random_transform(
        width,
        height,
        free,
        starts,
        goals,
        rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="corridor_order_reversal",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )

def make_cycle_pair_cross_exchange(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """
    A scalable unsolvable instance with a compact fully occupied core and
    long-moving, collision-free distractors.

    For 5 <= k < 8:
        The core is a fully occupied 2x2 cycle containing four agents.
        Two adjacent agents exchange goals while the other two retain their
        positions. Legal moves on a fully occupied cycle preserve cyclic
        order, so the adjacent transposition is impossible.

    For k >= 8:
        The core consists of two fully occupied 2x2 cycles connected by a
        single bridge edge. One anchor agent from each cycle is assigned a
        goal in the other cycle. In a fully occupied graph, every nontrivial
        simultaneous move is a rotation around a graph cycle. Since the
        bridge belongs to no cycle, no agent can cross it, making the goal
        assignment impossible.

    Agents outside the core occupy a disconnected induced path and all move
    in the same direction by the same distance. Their shortest paths are
    mutually collision-free and contain no repeated locations, so they
    increase the global joint configuration space without normally being
    incorporated into CBS-Star's unsatisfiable meta-agent.

    Supported on the default 10x10 grid:
        5 <= k <= 25
    """
    if k < 5 or k > 25:
        raise ValueError(
            "cycle_pair_cross_exchange requires 5 <= k <= 25"
        )

    if width < 10 or height < 10:
        raise ValueError(
            "cycle_pair_cross_exchange requires at least a 10x10 grid"
        )

    free: Set[Vertex] = set()
    starts: Dict[int, Vertex] = {}
    goals: Dict[int, Vertex] = {}

    # ============================================================
    # Unsolvable core
    # ============================================================

    cycle_1 = [
        (0, 0),  # top left
        (1, 0),  # top right
        (1, 1),  # bottom right
        (0, 1),  # bottom left
    ]

    if k < 8:
        # --------------------------------------------------------
        # Four-agent fully occupied cycle
        # --------------------------------------------------------

        free.update(cycle_1)

        starts = {
            agent + 1: cell
            for agent, cell in enumerate(cycle_1)
        }

        goals = dict(starts)

        # Adjacent transposition on a fully occupied cycle.
        goals[1], goals[2] = (
            goals[2],
            goals[1],
        )

        core_size = 4

    else:
        # --------------------------------------------------------
        # Eight-agent bridge-exchange core
        # --------------------------------------------------------
        #
        #   1---2
        #   |   |
        #   4---3---5---6
        #           |   |
        #           8---7
        #
        # The edge cycle_1[2] -- cycle_2[0] is the unique bridge.

        cycle_2 = [
            (2, 1),  # top left and bridge endpoint
            (3, 1),  # top right
            (3, 2),  # bottom right
            (2, 2),  # bottom left
        ]

        core_cells = cycle_1 + cycle_2
        free.update(core_cells)

        starts = {
            agent + 1: cell
            for agent, cell in enumerate(core_cells)
        }

        goals = dict(starts)

        agent_at = {
            cell: agent
            for agent, cell in starts.items()
        }

        # The first anchor is one step away from the bridge.
        anchor_1 = agent_at[cycle_1[1]]

        # The second anchor occupies the bridge endpoint.
        anchor_2 = agent_at[cycle_2[0]]

        goals[anchor_1] = cycle_2[0]
        goals[anchor_2] = cycle_1[1]

        core_size = 8

    core_agents = list(range(1, core_size + 1))

    # ============================================================
    # Long-moving disconnected distractors
    # ============================================================

    num_distractors = k - core_size

    if num_distractors > 0:
        # Induced path of length 32:
        #
        # row 5:  (0,5) -> ... -> (9,5)
        #                              |
        #                           (9,6)
        #                              |
        # row 7:  (9,7) -> ... -> (0,7)
        #          |
        #       (0,8)
        #          |
        # row 9:  (0,9) -> ... -> (9,9)
        #
        # Rows 3 and 4 separate this component from either core.

        distractor_path: List[Vertex] = []

        distractor_path.extend(
            (x, 5)
            for x in range(width)
        )

        distractor_path.append(
            (width - 1, 6)
        )

        distractor_path.extend(
            (x, 7)
            for x in range(width - 1, -1, -1)
        )

        distractor_path.append(
            (0, 8)
        )

        distractor_path.extend(
            (x, 9)
            for x in range(width)
        )

        if num_distractors >= len(distractor_path):
            raise ValueError(
                f"Cannot place {num_distractors} distractors "
                f"on a path of length {len(distractor_path)}"
            )

        free.update(distractor_path)

        # All distractors have the same positive displacement. At every
        # time step they preserve their order and therefore do not collide.
        displacement = (
            len(distractor_path) - num_distractors
        )

        for local_index in range(num_distractors):
            agent = core_size + 1 + local_index

            start_index = local_index
            goal_index = local_index + displacement

            starts[agent] = distractor_path[start_index]
            goals[agent] = distractor_path[goal_index]

    # ============================================================
    # Validation
    # ============================================================

    if len(starts) != k:
        raise AssertionError(
            f"Expected {k} agents, created {len(starts)}"
        )

    if len(set(starts.values())) != k:
        raise AssertionError(
            "Duplicate start locations were generated"
        )

    if len(set(goals.values())) != k:
        raise AssertionError(
            "Duplicate goal locations were generated"
        )

    free, starts, goals = apply_random_transform(
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rng=rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="cycle_pair_cross_exchange",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )

# def make_cycle_pair_cross_exchange(
#     width: int,
#     height: int,
#     k: int,
#     rng: random.Random,
#     instance_id: str,
#     rep: int,
#     seed: int,
# ) -> dict:
#     """
#     An eight-agent fully occupied bridge-exchange core together with
#     k-8 long-moving distractor agents.

#     Core:
#         Two fully occupied 2x2 cycles are connected by a single bridge.
#         One anchor goal from each cycle is assigned to an agent in the
#         other cycle. Because the graph is fully occupied, legal movement
#         is restricted to rotations around graph cycles. The bridge belongs
#         to no cycle, so no agent can cross it, making the instance
#         unsolvable.

#     Distractors:
#         Additional agents occupy a disconnected induced path. They all
#         travel in the same direction by the same distance and therefore
#         have conflict-free shortest paths. Their paths contain no repeated
#         locations before reaching their goals, so they should not normally
#         be included in CBS-Star's detected loops.

#         These agents enlarge the global joint configuration space and are
#         intended to make coupled solvers such as EPEA* more expensive
#         without enlarging CBS-Star's unsatisfiable meta-agent.

#     This construction supports 8 <= k <= 25 on a 10x10 grid.
#     """
#     if k < 8 or k > 25:
#         raise ValueError(
#             "cycle_pair_cross_exchange requires 8 <= k <= 25"
#         )

#     if width < 10 or height < 10:
#         raise ValueError(
#             "cycle_pair_cross_exchange requires at least a 10x10 grid"
#         )

#     # ============================================================
#     # Eight-agent unsatisfiable core
#     # ============================================================

#     # Two 2x2 cycles in staircase form:
#     #
#     #   a---b
#     #   |   |
#     #   d---c---e---f
#     #           |   |
#     #           h---g
#     #
#     # The edge c--e is the unique bridge between the cycles.

#     cycle_1 = [
#         (0, 0),  # top left
#         (1, 0),  # top right
#         (1, 1),  # bottom right: bridge endpoint
#         (0, 1),  # bottom left
#     ]

#     cycle_2 = [
#         (2, 1),  # top left: bridge endpoint
#         (3, 1),  # top right
#         (3, 2),  # bottom right
#         (2, 2),  # bottom left
#     ]

#     core_cells = cycle_1 + cycle_2
#     free: Set[Vertex] = set(core_cells)

#     starts: Dict[int, Vertex] = {
#         agent + 1: cell
#         for agent, cell in enumerate(core_cells)
#     }

#     goals: Dict[int, Vertex] = dict(starts)

#     agent_at = {
#         cell: agent
#         for agent, cell in starts.items()
#     }

#     # Choose an anchor in the first cycle that is one step away from the
#     # bridge, rather than exchanging the two bridge-endpoint agents directly.
#     anchor_1 = agent_at[cycle_1[1]]

#     # Choose the bridge-endpoint agent in the second cycle.
#     anchor_2 = agent_at[cycle_2[0]]

#     goals[anchor_1] = cycle_2[0]
#     goals[anchor_2] = cycle_1[1]

#     core_agents = list(range(1, 9))

#     # ============================================================
#     # Long disconnected snake corridor
#     # ============================================================

#     num_distractors = k - 8

#     if num_distractors > 0:
#         # This is an induced one-cell-wide path of length 32:
#         #
#         # row 5:  (0,5) -> ... -> (9,5)
#         #                              |
#         #                           (9,6)
#         #                              |
#         # row 7:  (9,7) -> ... -> (0,7)
#         #          |
#         #       (0,8)
#         #          |
#         # row 9:  (0,9) -> ... -> (9,9)
#         #
#         # Rows 3 and 4 remain blocked, separating this component from
#         # the unsatisfiable core.

#         distractor_path: List[Vertex] = []

#         distractor_path.extend(
#             (x, 5)
#             for x in range(width)
#         )

#         distractor_path.append(
#             (width - 1, 6)
#         )

#         distractor_path.extend(
#             (x, 7)
#             for x in range(width - 1, -1, -1)
#         )

#         distractor_path.append(
#             (0, 8)
#         )

#         distractor_path.extend(
#             (x, 9)
#             for x in range(width)
#         )

#         if num_distractors >= len(distractor_path):
#             raise ValueError(
#                 "Too many distractors for the available snake corridor"
#             )

#         free.update(distractor_path)

#         # Agent i starts at path position i and reaches the corresponding
#         # position near the other end. Every distractor moves by exactly
#         # the same number of steps.
#         displacement = (
#             len(distractor_path) - num_distractors
#         )

#         if displacement <= 0:
#             raise ValueError(
#                 "The distractor displacement must be positive"
#             )

#         for local_index in range(num_distractors):
#             agent = 9 + local_index

#             start_index = local_index
#             goal_index = local_index + displacement

#             starts[agent] = distractor_path[start_index]
#             goals[agent] = distractor_path[goal_index]

#     if len(starts) != k:
#         raise AssertionError(
#             f"Expected {k} agents, created {len(starts)}"
#         )

#     if len(set(starts.values())) != k:
#         raise AssertionError(
#             "Duplicate start locations were generated"
#         )

#     if len(set(goals.values())) != k:
#         raise AssertionError(
#             "Duplicate goal locations were generated"
#         )

#     # Random grid symmetries preserve the disconnected components and
#     # the bridge invariant.
#     free, starts, goals = apply_random_transform(
#         width=width,
#         height=height,
#         free=free,
#         starts=starts,
#         goals=goals,
#         rng=rng,
#     )

#     return make_instance_dict(
#         instance_id=instance_id,
#         cls_name="cycle_pair_cross_exchange",
#         width=width,
#         height=height,
#         free=free,
#         starts=starts,
#         goals=goals,
#         rep=rep,
#         seed=seed,
#         core_agents=core_agents,
#     )

def make_cycle_leaf_cross_exchange(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """
    A five-agent fully occupied cycle-and-leaf core with a cyclic
    cross-bridge goal transfer and long-moving distractors.

    Core structure:

        1 --- 2
        |     |
        4 --- 3 --- 5

    Vertices 1, 2, 3, and 4 form a fully occupied 2x2 cycle.
    Vertex 5 is a fully occupied leaf attached to vertex 3 by a bridge.

    The goal assignment contains the following three-agent cycle:

        agent 3 -> the leaf vertex,
        agent 5 -> agent 4's start vertex,
        agent 4 -> agent 3's start vertex.

    Agents 1 and 2 retain their initial vertices as goals.

    The core is unsolvable because the graph is fully occupied. Every
    nontrivial legal simultaneous move must be a rotation around a graph
    cycle. The edge connecting vertices 3 and 5 is a bridge and belongs
    to no cycle, so no agent can traverse it.

    Compared with a direct cycle-leaf swap, the three-agent transfer
    produces overlapping interactions around the bridge and the cycle.
    This is intended to make ODrM* grow a collision group containing all
    five core agents rather than identifying a simple two-agent
    infeasibility certificate.

    Agents 6,...,k are placed on a disconnected induced snake path. They
    all move forward by the same distance, making their individual
    shortest paths mutually collision-free and free of repeated
    locations.

    Supported on the default 10x10 grid:
        5 <= k <= 25
    """
    if k < 5 or k > 25:
        raise ValueError(
            "cycle_leaf_cross_exchange requires 5 <= k <= 25"
        )

    if width < 10 or height < 10:
        raise ValueError(
            "cycle_leaf_cross_exchange requires at least a 10x10 grid"
        )

    # ============================================================
    # Five-agent unsatisfiable core
    # ============================================================

    cycle = [
        (0, 0),  # agent 1: top left
        (1, 0),  # agent 2: top right
        (1, 1),  # agent 3: bottom right and bridge endpoint
        (0, 1),  # agent 4: bottom left
    ]

    leaf = (2, 1)  # agent 5

    core_cells = cycle + [leaf]
    free: Set[Vertex] = set(core_cells)

    starts: Dict[int, Vertex] = {
        agent + 1: cell
        for agent, cell in enumerate(core_cells)
    }

    goals: Dict[int, Vertex] = dict(starts)

    # Three-agent cyclic transfer:
    #
    #   agent 3: bridge endpoint -> leaf
    #   agent 5: leaf -> bottom-left cycle vertex
    #   agent 4: bottom-left -> bridge endpoint
    #
    # In terms of occupied goal slots:
    #
    #   3 -> 5 -> 4 -> 3
    goals[3] = leaf
    goals[4] = cycle[2]
    goals[5] = cycle[3]

    core_agents = [1, 2, 3, 4, 5]

    # ============================================================
    # Long-moving disconnected distractors
    # ============================================================

    num_distractors = k - 5

    if num_distractors > 0:
        # Induced snake path of length 43:
        #
        # row 3:  (0,3) -> ... -> (9,3)
        #                              |
        #                           (9,4)
        #                              |
        # row 5:  (9,5) -> ... -> (0,5)
        #          |
        #       (0,6)
        #          |
        # row 7:  (0,7) -> ... -> (9,7)
        #                              |
        #                           (9,8)
        #                              |
        # row 9:  (9,9) -> ... -> (0,9)
        #
        # Row 2 remains blocked, separating this component from
        # the five-agent core.

        distractor_path: List[Vertex] = []
        lane_rows = [3, 5, 7, 9]

        for lane_index, y in enumerate(lane_rows):
            if lane_index % 2 == 0:
                x_values = range(width)
                ending_x = width - 1
            else:
                x_values = range(width - 1, -1, -1)
                ending_x = 0

            distractor_path.extend(
                (x, y)
                for x in x_values
            )

            if lane_index < len(lane_rows) - 1:
                distractor_path.append(
                    (ending_x, y + 1)
                )

        if num_distractors >= len(distractor_path):
            raise ValueError(
                f"Cannot place {num_distractors} distractors "
                f"on a path of length {len(distractor_path)}"
            )

        free.update(distractor_path)

        # All distractors move forward by the same distance. Their
        # relative order is therefore preserved at every time step.
        displacement = (
            len(distractor_path) - num_distractors
        )

        if displacement <= 0:
            raise ValueError(
                "Distractor displacement must be positive"
            )

        for local_index in range(num_distractors):
            agent = 6 + local_index

            start_index = local_index
            goal_index = local_index + displacement

            starts[agent] = distractor_path[start_index]
            goals[agent] = distractor_path[goal_index]

    # ============================================================
    # Validation
    # ============================================================

    if len(starts) != k:
        raise AssertionError(
            f"Expected {k} agents, created {len(starts)}"
        )

    if len(goals) != k:
        raise AssertionError(
            f"Expected {k} goals, created {len(goals)}"
        )

    if len(set(starts.values())) != k:
        raise AssertionError(
            "Duplicate start locations were generated"
        )

    if len(set(goals.values())) != k:
        raise AssertionError(
            "Duplicate goal locations were generated"
        )

    free, starts, goals = apply_random_transform(
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rng=rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="cycle_leaf_cross_exchange",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )
    

def make_fully_occupied_permutation(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """
    A fully occupied path with a nontrivial cyclic permutation of agents.
    """
    path = snake_corridor(width, height)

    if k > len(path):
        raise ValueError(
            f"fully_occupied_permutation with k={k} requires {k} path cells, "
            f"but only {len(path)} are available"
        )

    start_idx = rng.randint(0, len(path) - k)
    cells = path[start_idx:start_idx + k]

    free = set(cells)

    starts = {
        a + 1: cells[a]
        for a in range(k)
    }

    goals = {
        a + 1: cells[(a + 1) % k]
        for a in range(k)
    }

    core_agents = list(range(1, k + 1))

    free, starts, goals = apply_random_transform(
        width,
        height,
        free,
        starts,
        goals,
        rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="fully_occupied_permutation",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )


def make_star_leaf_permutation(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """
    Four core agents occupy the leaves of a star-shaped tree with an empty center.
    Remaining agents are stationary isolated bystanders.
    """
    if k < 4:
        raise ValueError("star_leaf_permutation requires k >= 4")

    possible_centers = [
        (x, y)
        for x in range(1, width - 1)
        for y in range(1, height - 1)
    ]

    center = rng.choice(possible_centers)
    cx, cy = center

    top = (cx, cy - 1)
    right = (cx + 1, cy)
    bottom = (cx, cy + 1)
    left = (cx - 1, cy)

    free = {center, top, right, bottom, left}

    starts = {
        1: top,
        2: right,
        3: bottom,
        4: left,
    }

    goals = {
        1: right,
        2: bottom,
        3: left,
        4: top,
    }

    core_agents = [1, 2, 3, 4]

    if k > 4:
        free, starts, goals, _ = add_isolated_bystanders(
            width=width,
            height=height,
            free=free,
            starts=starts,
            goals=goals,
            next_agent=5,
            count=k - 4,
            rng=rng,
        )

    free, starts, goals = apply_random_transform(
        width,
        height,
        free,
        starts,
        goals,
        rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="star_leaf_permutation",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )



# ============================================================
# Localized unsatisfiable core with mobile distractors
# ============================================================

def make_localized_cycle_unsat(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """
    Four agents form a small unsolvable core on a fully occupied 2x2 cycle.
    Every additional agent is a mobile distractor placed on a disconnected
    one-cell-wide lane.

    Core:
        The four cycle vertices are fully occupied. Agents 1 and 2 must swap,
        while agents 3 and 4 retain their vertices. On a fully occupied cycle,
        legal moves can only preserve the cyclic order of the agents, so this
        adjacent transposition is impossible.

    Distractors:
        Agents 5..k are distributed across disconnected horizontal lanes. All
        agents on a lane move in the same direction by the same distance, so
        their independent shortest paths are collision-free. The lanes create
        many irrelevant global configurations for LaCAM while CBS-Star can
        potentially isolate the four-agent unsatisfiable core.

    On a 10x10 grid, rows 3, 5, 7, and 9 provide four disconnected
    distractor lanes. Distractors are distributed as evenly as possible, and
    each lane uses the largest common displacement that fits its agents. Thus,
    every distractor remains mobile while the construction supports the default
    benchmark range up to k=25.
    """
    core_size = 4

    if k < core_size:
        raise ValueError(
            f"localized_cycle_unsat requires k >= {core_size}"
        )

    if width < 2:
        raise ValueError(
            "localized_cycle_unsat requires width >= 2 so distractors can move"
        )

    if height < 4:
        raise ValueError(
            "localized_cycle_unsat requires height >= 4"
        )

    # A fully occupied 2x2 cycle in the upper-left corner.
    cycle = [
        (0, 0),
        (1, 0),
        (1, 1),
        (0, 1),
    ]

    free: Set[Vertex] = set(cycle)

    starts: Dict[int, Vertex] = {
        1: cycle[0],
        2: cycle[1],
        3: cycle[2],
        4: cycle[3],
    }

    # Swap adjacent agents 1 and 2. Agents 3 and 4 stay in place.
    # This is not a cyclic rotation and is therefore unreachable.
    goals: Dict[int, Vertex] = {
        1: cycle[1],
        2: cycle[0],
        3: cycle[2],
        4: cycle[3],
    }

    core_agents = [1, 2, 3, 4]
    num_distractors = k - core_size

    # Row 2 is left blocked, separating the core from the first lane.
    # Every other row is also blocked, separating adjacent lanes.
    lane_rows = list(range(3, height, 2))

    if num_distractors > 0 and not lane_rows:
        raise ValueError(
            "localized_cycle_unsat has no room for distractor lanes; "
            "increase height"
        )

    # If a lane contains m agents and all are shifted by d cells, then
    # m + d <= width. Requiring each distractor to move at least one step gives
    # a capacity of width - 1 agents per lane.
    capacity_per_lane = width - 1
    total_capacity = len(lane_rows) * capacity_per_lane

    if num_distractors > total_capacity:
        raise ValueError(
            f"localized_cycle_unsat with k={k} needs room for "
            f"{num_distractors} distractors, but a {width}x{height} map "
            f"supports only {total_capacity} mobile distractors. "
            "Increase width or height."
        )

    # Distribute distractors as evenly as possible across the lanes. This
    # maximizes each lane's common travel distance.
    lane_counts = [0] * len(lane_rows)
    for idx in range(num_distractors):
        lane_counts[idx % len(lane_rows)] += 1

    next_agent = core_size + 1

    for lane_idx, (y, count) in enumerate(zip(lane_rows, lane_counts)):
        if count == 0:
            continue

        # Make the entire row a one-cell-wide disconnected path component.
        free.update((x, y) for x in range(width))

        # Use the largest common displacement that fits all agents in the lane.
        # Because count <= width - 1, every distractor moves at least one step.
        travel = width - count
        if travel < 1:
            raise AssertionError("Distractor lane travel invariant violated")

        # Alternate direction between lanes. Agents on the same lane all move
        # together, preserving their order and avoiding collisions.
        move_right = lane_idx % 2 == 0

        if move_right:
            start_xs = list(range(count))
            goal_xs = [x + travel for x in start_xs]
        else:
            start_xs = list(range(width - count, width))
            goal_xs = [x - travel for x in start_xs]

        for sx, gx in zip(start_xs, goal_xs):
            starts[next_agent] = (sx, y)
            goals[next_agent] = (gx, y)
            next_agent += 1

    if next_agent != k + 1:
        raise AssertionError(
            f"Expected to create {k} agents, created {next_agent - 1}"
        )

    # Randomly rotate or reflect square instances to vary repetitions while
    # preserving all graph-theoretic properties of the construction.
    free, starts, goals = apply_random_transform(
        width,
        height,
        free,
        starts,
        goals,
        rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="localized_cycle_unsat",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )


# ============================================================
# Cycle non-rotation helpers
# ============================================================

def rectangle_perimeter_cycle(
    w: int,
    h: int,
    x0: int,
    y0: int,
) -> List[Vertex]:
    """
    Return cells along the perimeter of a w-by-h rectangle in cyclic order.
    """
    if w < 2 or h < 2:
        raise ValueError("Rectangle cycle requires w,h >= 2")

    cells: List[Vertex] = []

    for x in range(x0, x0 + w):
        cells.append((x, y0))

    for y in range(y0 + 1, y0 + h):
        cells.append((x0 + w - 1, y))

    for x in range(x0 + w - 2, x0 - 1, -1):
        cells.append((x, y0 + h - 1))

    for y in range(y0 + h - 2, y0, -1):
        cells.append((x0, y))

    return cells


def cycle_38_or_40(
    width: int,
    height: int,
    length: int,
) -> List[Vertex]:
    """
    Construct an induced cycle of length 38 or 40 inside a 10x10 grid.
    """
    if width < 10 or height < 10:
        raise ValueError("cycle_38_or_40 requires at least a 10x10 grid")

    if length not in (38, 40):
        raise ValueError("Only length 38 or 40 is supported by this helper")

    cells: List[Vertex] = []

    # Top edge with one inward detour. This increases the outer perimeter by 2.
    cells.extend([
        (0, 0),
        (1, 0),
        (2, 0),
        (2, 1),
        (3, 1),
        (4, 1),
        (4, 0),
        (5, 0),
        (6, 0),
        (7, 0),
        (8, 0),
        (9, 0),
    ])

    # Right side.
    for y in range(1, 10):
        cells.append((9, y))

    if length == 40:
        # Bottom edge with a second inward detour. This adds another +2.
        cells.extend([
            (8, 9),
            (7, 9),
            (7, 8),
            (6, 8),
            (5, 8),
            (5, 9),
            (4, 9),
            (3, 9),
            (2, 9),
            (1, 9),
            (0, 9),
        ])
    else:
        # Plain bottom edge.
        for x in range(8, -1, -1):
            cells.append((x, 9))

    # Left side.
    for y in range(8, 0, -1):
        cells.append((0, y))

    if len(cells) != length:
        raise AssertionError(f"Expected cycle length {length}, got {len(cells)}")

    if not is_induced_cycle(cells, width, height):
        raise AssertionError(f"Constructed length-{length} cycle is not induced")

    return cells


def make_cycle_cells(
    width: int,
    height: int,
    length: int,
    rng: random.Random,
) -> List[Vertex]:
    """
    Construct an induced simple cycle of the requested even length.
    """
    if length % 2 != 0:
        raise ValueError("Cycle length must be even")

    if length < 4 or length > 40:
        raise ValueError("This generator supports even cycle lengths in [4, 40]")

    if length in (38, 40):
        return cycle_38_or_40(width, height, length)

    candidates = []

    for w in range(2, width + 1):
        for h in range(2, height + 1):
            if 2 * (w + h) - 4 != length:
                continue

            # A 2x2 rectangle is a valid 4-cycle.
            # But 2xh or wx2 with length > 4 is a ladder, not a simple cycle.
            if length > 4 and (w < 3 or h < 3):
                continue

            candidates.append((w, h))

    if not candidates:
        raise ValueError(
            f"Could not build an induced cycle of length {length} on {width}x{height}"
        )

    rng.shuffle(candidates)

    for w, h in candidates:
        positions = [
            (x0, y0)
            for x0 in range(width - w + 1)
            for y0 in range(height - h + 1)
        ]
        rng.shuffle(positions)

        for x0, y0 in positions:
            cells = rectangle_perimeter_cycle(w, h, x0, y0)

            if is_induced_cycle(cells, width, height):
                return cells

    raise ValueError(
        f"Could not build an induced cycle of length {length} on {width}x{height}"
    )

def is_induced_cycle(
    cells: List[Vertex],
    width: int,
    height: int,
) -> bool:
    """
    Return True iff the given cells induce a single simple cycle
    in the 4-neighbor grid graph.
    """
    if len(cells) != len(set(cells)):
        return False

    S = set(cells)

    if len(S) < 4:
        return False

    # Every vertex in an induced cycle must have degree exactly 2.
    for v in S:
        deg = sum(
            1
            for u in neighbors4(v)
            if in_bounds(u, width, height) and u in S
        )
        if deg != 2:
            return False

    # Check connectedness.
    start = next(iter(S))
    q = deque([start])
    seen = {start}

    while q:
        v = q.popleft()
        for u in neighbors4(v):
            if u in S and u not in seen:
                seen.add(u)
                q.append(u)

    return seen == S


def is_cyclic_rotation_assignment(
    cycle: List[Vertex],
    starts: Dict[int, Vertex],
    goals: Dict[int, Vertex],
) -> bool:
    """
    Return True iff the goal assignment is a cyclic rotation of the start
    assignment along the given cycle.
    """
    pos = {v: i for i, v in enumerate(cycle)}
    n = len(cycle)

    offsets = set()

    for a in starts:
        offsets.add((pos[goals[a]] - pos[starts[a]]) % n)

    return len(offsets) == 1

def make_cycle_non_rotation(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """
    A fully occupied cycle whose goal assignment is not a cyclic rotation.

    If k is odd, use k-1 agents in the cycle and one isolated bystander.
    """
    if k < 5:
        raise ValueError("cycle_non_rotation requires k >= 5")

    cycle_len = k if k % 2 == 0 else k - 1

    if cycle_len < 4:
        cycle_len = 4

    cycle = make_cycle_cells(width, height, cycle_len, rng)

    free = set(cycle)

    starts = {
        a + 1: cycle[a]
        for a in range(cycle_len)
    }

    goals = {
        a + 1: cycle[a]
        for a in range(cycle_len)
    }

    # Non-rotation permutation: swap adjacent agents 1 and 2.
    goals[1] = cycle[1]
    goals[2] = cycle[0]

    core_agents = list(range(1, cycle_len + 1))

    if k > cycle_len:
        free, starts, goals, _ = add_isolated_bystanders(
            width=width,
            height=height,
            free=free,
            starts=starts,
            goals=goals,
            next_agent=cycle_len + 1,
            count=k - cycle_len,
            rng=rng,
        )

    free, starts, goals = apply_random_transform(
        width,
        height,
        free,
        starts,
        goals,
        rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="cycle_non_rotation",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )



# ============================================================
# Additional selected benchmark classes
# ============================================================

def _long_disconnected_snake_path(
    width: int,
    lane_rows: List[int],
) -> List[Vertex]:
    """Construct an induced snake path using rows separated by blocked rows."""
    path: List[Vertex] = []

    for lane_index, y in enumerate(lane_rows):
        if lane_index % 2 == 0:
            x_values = range(width)
            ending_x = width - 1
        else:
            x_values = range(width - 1, -1, -1)
            ending_x = 0

        path.extend((x, y) for x in x_values)

        if lane_index < len(lane_rows) - 1:
            path.append((ending_x, y + 1))

    return path


def make_localized_large_cycle_non_rotation(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """Eight-agent fully occupied non-rotation cycle plus mobile distractors.

    The unsatisfiable core is the perimeter of a 3x3 square. Its eight
    vertices are fully occupied, and two adjacent agents exchange goals while
    the remaining six keep their own goals. A legal move in a fully occupied
    simple cycle preserves cyclic order, so this adjacent transposition is
    impossible.

    Additional agents move collision-free along a disconnected induced snake
    path. They enlarge the global problem without enlarging the unsatisfiable
    core that CBS* must merge.
    """
    if k < 8 or k > 25:
        raise ValueError(
            "localized_large_cycle_non_rotation requires 8 <= k <= 25"
        )

    if width < 10 or height < 10:
        raise ValueError(
            "localized_large_cycle_non_rotation requires at least 10x10"
        )

    cycle = [
        (0, 0),
        (1, 0),
        (2, 0),
        (2, 1),
        (2, 2),
        (1, 2),
        (0, 2),
        (0, 1),
    ]

    free: Set[Vertex] = set(cycle)
    starts: Dict[int, Vertex] = {
        agent + 1: cell
        for agent, cell in enumerate(cycle)
    }
    goals: Dict[int, Vertex] = dict(starts)

    goals[1], goals[2] = goals[2], goals[1]
    core_agents = list(range(1, 9))

    num_distractors = k - 8

    if num_distractors > 0:
        distractor_path = _long_disconnected_snake_path(
            width,
            [5, 7, 9],
        )

        if num_distractors >= len(distractor_path):
            raise ValueError("Too many distractors for the snake path")

        free.update(distractor_path)
        displacement = len(distractor_path) - num_distractors

        for local_index in range(num_distractors):
            agent = 9 + local_index
            starts[agent] = distractor_path[local_index]
            goals[agent] = distractor_path[local_index + displacement]

    free, starts, goals = apply_random_transform(
        width,
        height,
        free,
        starts,
        goals,
        rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="localized_large_cycle_non_rotation",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )


def make_cycle_leaf_direct_swap(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """Five-agent cycle-and-leaf direct swap plus mobile distractors.

    This is a deliberately simpler counterpart to
    ``cycle_leaf_cross_exchange``. The agent at the cycle-side bridge endpoint
    swaps goals directly with the leaf agent. The fully occupied bridge cannot
    be traversed by any legal simultaneous cycle rotation, so the instance is
    unsolvable. For k >= 15, the two algorithms are typically of the same
    order of magnitude on this class.
    """
    if k < 5 or k > 40:
        raise ValueError("cycle_leaf_direct_swap requires 5 <= k <= 40")

    if width < 10 or height < 10:
        raise ValueError("cycle_leaf_direct_swap requires at least 10x10")

    cycle = [
        (0, 0),
        (1, 0),
        (1, 1),
        (0, 1),
    ]
    leaf = (2, 1)
    core = cycle + [leaf]

    free: Set[Vertex] = set(core)
    starts: Dict[int, Vertex] = {
        agent + 1: cell
        for agent, cell in enumerate(core)
    }
    goals: Dict[int, Vertex] = dict(starts)

    # Direct exchange across the bridge: agent 3 is at the cycle-side
    # endpoint and agent 5 is at the leaf.
    goals[3], goals[5] = goals[5], goals[3]
    core_agents = [1, 2, 3, 4, 5]

    num_distractors = k - 5

    if num_distractors > 0:
        distractor_path = _long_disconnected_snake_path(
            width,
            [3, 5, 7, 9],
        )

        if num_distractors >= len(distractor_path):
            raise ValueError("Too many distractors for the snake path")

        free.update(distractor_path)
        displacement = len(distractor_path) - num_distractors

        for local_index in range(num_distractors):
            agent = 6 + local_index
            starts[agent] = distractor_path[local_index]
            goals[agent] = distractor_path[local_index + displacement]

    free, starts, goals = apply_random_transform(
        width,
        height,
        free,
        starts,
        goals,
        rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="cycle_leaf_direct_swap",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )




def _fixed_bridge_rectangle_cycle(
    width: int,
    height: int,
    length: int,
    need_leaf_room: bool,
) -> List[Vertex]:
    """Build an induced rectangle cycle attached to the core by one bridge.

    The core occupies the 2x2 square at x in {0, 1}, y in {0, 1}. The
    distractor cycle starts at (2, 1), so the edge (1, 1)--(2, 1) is the only
    connection between the two subgraphs. If ``need_leaf_room`` is true, the
    chosen rectangle also leaves one free cell to the right of its bottom-right
    corner for a stationary odd-agent remainder.
    """
    if length < 8 or length % 2 != 0:
        raise ValueError(
            "The bridge-connected distractor cycle must have even length >= 8"
        )

    x0, y0 = 2, 1
    candidates: List[Tuple[int, int]] = []

    for w in range(3, width - x0 + 1):
        for h in range(3, height - y0 + 1):
            if 2 * (w + h) - 4 != length:
                continue

            if need_leaf_room and x0 + w >= width:
                continue

            candidates.append((w, h))

    if not candidates:
        raise ValueError(
            f"Cannot embed a length-{length} bridge-connected cycle on "
            f"a {width}x{height} grid"
        )

    # Prefer a compact, nearly square cycle. This keeps the construction away
    # from the grid boundary and leaves room for the optional stationary leaf.
    candidates.sort(key=lambda item: (abs(item[0] - item[1]), max(item), item))
    w, h = candidates[0]

    cycle = rectangle_perimeter_cycle(w, h, x0, y0)

    if not is_induced_cycle(cycle, width, height):
        raise AssertionError("The bridge-connected distractor cycle is not induced")

    return cycle


def make_bridge_connected_rotating_distractors(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """One connected, fully occupied graph with a fixed unsatisfiable core.

    Structure
    ---------
    A fully occupied 2x2 cycle is connected by one bridge edge to a second,
    fully occupied cycle. Agents 1 and 2 perform an impossible adjacent
    transposition in the core. The agents on the second cycle have a valid
    common cyclic rotation as their goal assignment.

    The entire free graph is one connected component and every free vertex is
    occupied. Therefore every non-wait simultaneous move is a union of cycle
    rotations. The connecting edge is a bridge and belongs to no graph cycle,
    so no agent can cross between the core and distractor regions. The
    distractors are graph-connected to the core but dynamically independent.

    For odd ``k - 4``, one additional stationary agent occupies a leaf attached
    by a second bridge to the distractor cycle. The remaining distractors still
    occupy an even cycle and perform a valid rotation.

    The default 10x10 benchmark supports 12 <= k <= 25, including
    k in {15, 20, 25}.
    """
    if k < 12 or k > 25:
        raise ValueError(
            "bridge_connected_rotating_distractors requires 12 <= k <= 25"
        )

    if width < 10 or height < 10:
        raise ValueError(
            "bridge_connected_rotating_distractors requires at least 10x10"
        )

    core_cycle = [
        (0, 0),
        (1, 0),
        (1, 1),  # core-side bridge endpoint
        (0, 1),
    ]

    remaining = k - len(core_cycle)
    has_stationary_leaf = remaining % 2 == 1
    moving_distractors = remaining - int(has_stationary_leaf)

    distractor_cycle = _fixed_bridge_rectangle_cycle(
        width=width,
        height=height,
        length=moving_distractors,
        need_leaf_room=has_stationary_leaf,
    )

    # rectangle_perimeter_cycle starts at (2, 1), adjacent to the core bridge
    # endpoint (1, 1). No other core/distractor pair is adjacent.
    if distractor_cycle[0] != (2, 1):
        raise AssertionError("Unexpected distractor-cycle bridge endpoint")

    free: Set[Vertex] = set(core_cycle) | set(distractor_cycle)
    starts: Dict[int, Vertex] = {}
    goals: Dict[int, Vertex] = {}

    for offset, cell in enumerate(core_cycle):
        agent = offset + 1
        starts[agent] = cell
        goals[agent] = cell

    # Adjacent transposition in a fully occupied cycle: not a cyclic rotation.
    goals[1], goals[2] = goals[2], goals[1]
    core_agents = [1, 2, 3, 4]

    first_distractor = 5
    for offset, cell in enumerate(distractor_cycle):
        agent = first_distractor + offset
        starts[agent] = cell

    # A common clockwise shift shorter than half the cycle gives every moving
    # distractor a unique shortest direction and collision-free joint motion.
    rotation = max(1, len(distractor_cycle) // 4)
    if rotation >= len(distractor_cycle) / 2:
        rotation = 1

    for offset, _cell in enumerate(distractor_cycle):
        agent = first_distractor + offset
        goals[agent] = distractor_cycle[
            (offset + rotation) % len(distractor_cycle)
        ]

    if has_stationary_leaf:
        # Attach a leaf to the bottom-right corner of the rectangle. It is
        # adjacent to exactly one free vertex and hence connected by a bridge.
        max_x = max(x for x, _y in distractor_cycle)
        max_y = max(y for _x, y in distractor_cycle)
        leaf = (max_x + 1, max_y)

        if not in_bounds(leaf, width, height) or leaf in free:
            raise AssertionError("Could not place the stationary bridge leaf")

        adjacent_free = [u for u in neighbors4(leaf) if u in free]
        if len(adjacent_free) != 1:
            raise AssertionError(
                "The stationary remainder must be attached by exactly one bridge"
            )

        agent = first_distractor + len(distractor_cycle)
        free.add(leaf)
        starts[agent] = leaf
        goals[agent] = leaf

    if len(free) != k or set(starts.values()) != free or set(goals.values()) != free:
        raise AssertionError(
            "The bridge-connected construction must be fully occupied"
        )

    # Verify that the free graph is a single connected component before the
    # optional grid symmetry is applied.
    graph = grid_graph(width, height, all_cells(width, height) - free)
    seen = {next(iter(free))}
    queue = deque(seen)
    while queue:
        vertex = queue.popleft()
        for neighbor in graph[vertex]:
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)

    if seen != free:
        raise AssertionError("The bridge-connected map is not connected")

    free, starts, goals = apply_random_transform(
        width,
        height,
        free,
        starts,
        goals,
        rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="bridge_connected_rotating_distractors",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )



def _embedded_rectangle_cycle(
    width: int,
    height: int,
    length: int,
    x0: int,
    y0: int,
) -> List[Vertex]:
    """Construct an induced rectangular cycle of a specified even length."""
    if length < 4 or length % 2 != 0:
        raise ValueError("Rectangle-cycle length must be even and at least 4")

    candidates: List[Tuple[int, int]] = []

    for w in range(2, width - x0 + 1):
        for h in range(2, height - y0 + 1):
            if 2 * (w + h) - 4 != length:
                continue

            # Except for the 2x2 four-cycle, width or height 2 creates a
            # ladder with extra grid edges rather than an induced cycle.
            if length > 4 and (w < 3 or h < 3):
                continue

            candidates.append((w, h))

    if not candidates:
        raise ValueError(
            f"Cannot embed a length-{length} cycle at ({x0}, {y0}) "
            f"on a {width}x{height} grid"
        )

    candidates.sort(key=lambda item: (abs(item[0] - item[1]), max(item), item))
    w, h = candidates[0]
    cycle = rectangle_perimeter_cycle(w, h, x0, y0)

    if not is_induced_cycle(cycle, width, height):
        raise AssertionError("Embedded rectangle is not an induced cycle")

    return cycle


def make_bridge_connected_cycle_exchange(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """Fully occupied cycles connected by a bridge, with a cross-cycle exchange.

    All k agents belong to one connected, fully occupied unsolvable core.
    For even k, a four-vertex cycle is connected directly to a cycle of
    length k-4. For odd k, one occupied connector vertex is inserted between
    the cycles and the second cycle has length k-5.

    The goals exchange one agent from each cycle. Agents may rotate within
    either cycle, but no legal fully occupied motion can traverse a bridge,
    so the cross-cycle exchange is impossible.
    """
    if k < 12 or k > 25:
        raise ValueError(
            "bridge_connected_cycle_exchange requires 12 <= k <= 25"
        )

    if width < 10 or height < 10:
        raise ValueError(
            "bridge_connected_cycle_exchange requires at least a 10x10 grid"
        )

    left_cycle = [
        (0, 0),
        (1, 0),
        (1, 1),  # bridge-side vertex
        (0, 1),
    ]

    has_connector = (k % 2 == 1)
    connector: Optional[Vertex] = (2, 1) if has_connector else None
    right_x0 = 3 if has_connector else 2
    right_cycle_length = k - len(left_cycle) - int(has_connector)

    right_cycle = _embedded_rectangle_cycle(
        width=width,
        height=height,
        length=right_cycle_length,
        x0=right_x0,
        y0=1,
    )

    # The first right-cycle vertex is the unique cycle endpoint of the bridge
    # or bridge path.
    if right_cycle[0] != (right_x0, 1):
        raise AssertionError("Unexpected right-cycle bridge endpoint")

    free: Set[Vertex] = set(left_cycle) | set(right_cycle)
    if connector is not None:
        free.add(connector)

    starts: Dict[int, Vertex] = {}
    goals: Dict[int, Vertex] = {}

    ordered_cells = list(left_cycle)
    if connector is not None:
        ordered_cells.append(connector)
    ordered_cells.extend(right_cycle)

    for index, cell in enumerate(ordered_cells):
        agent = index + 1
        starts[agent] = cell
        goals[agent] = cell

    # Exchange a non-bridge agent from the left cycle with a non-bridge agent
    # from the right cycle. Each agent can individually reach its assigned
    # goal, but the exchange cannot be realized jointly across the bridge.
    left_agent = ordered_cells.index(left_cycle[1]) + 1
    right_target_cell = right_cycle[len(right_cycle) // 2]
    right_agent = ordered_cells.index(right_target_cell) + 1
    goals[left_agent], goals[right_agent] = (
        goals[right_agent],
        goals[left_agent],
    )

    if len(free) != k:
        raise AssertionError(f"Expected {k} free vertices, created {len(free)}")

    if set(starts.values()) != free or set(goals.values()) != free:
        raise AssertionError(
            "The bridge-connected exchange must be a fully occupied permutation"
        )

    # Confirm that the construction is connected.
    graph = grid_graph(width, height, all_cells(width, height) - free)
    queue = deque([ordered_cells[0]])
    seen = {ordered_cells[0]}

    while queue:
        vertex = queue.popleft()
        for neighbor in graph[vertex]:
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)

    if seen != free:
        raise AssertionError("Bridge-connected cycle exchange is not connected")

    core_agents = list(range(1, k + 1))

    free, starts, goals = apply_random_transform(
        width,
        height,
        free,
        starts,
        goals,
        rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="bridge_connected_cycle_exchange",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )


def make_partially_occupied_cycle_transposition(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """A cycle with one or two holes and an impossible adjacent transposition.

    The cycle has k+1 vertices for odd k and k+2 vertices for even k, leaving
    one or two empty vertices. The holes allow extensive motion, but agents
    cannot overtake one another on a cycle, so their cyclic order is invariant.
    Exchanging the goals of two adjacent agents is therefore infeasible.

    Increasing k enlarges the cycle and keeps all k agents in the unsolvable
    core rather than introducing separate distractors.
    """
    if k < 4:
        raise ValueError(
            "partially_occupied_cycle_transposition requires k >= 4"
        )

    cycle_length = k + 1 if k % 2 == 1 else k + 2

    if cycle_length > 40:
        raise ValueError(
            "partially_occupied_cycle_transposition requires cycle length <= 40"
        )

    cycle = make_cycle_cells(width, height, cycle_length, rng)
    free: Set[Vertex] = set(cycle)

    occupied_cells = cycle[:k]
    starts: Dict[int, Vertex] = {
        agent + 1: cell
        for agent, cell in enumerate(occupied_cells)
    }
    goals: Dict[int, Vertex] = dict(starts)

    # Adjacent transposition violates the invariant cyclic ordering.
    goals[1], goals[2] = goals[2], goals[1]

    num_holes = cycle_length - k
    if num_holes not in (1, 2):
        raise AssertionError("Expected one or two empty cycle vertices")

    core_agents = list(range(1, k + 1))

    free, starts, goals = apply_random_transform(
        width,
        height,
        free,
        starts,
        goals,
        rng,
    )

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="partially_occupied_cycle_transposition",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )


# ============================================================
# Generator dispatch
# ============================================================

def generate_unsolvable_instance(
    cls_name: str,
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    if cls_name == "corridor_swap":
        return make_corridor_swap(width, height, k, rng, instance_id, rep, seed)

    if cls_name == "bridge_connected_cycle_exchange":
        return make_bridge_connected_cycle_exchange(
            width, height, k, rng, instance_id, rep, seed
        )

    if cls_name == "partially_occupied_cycle_transposition":
        return make_partially_occupied_cycle_transposition(
            width, height, k, rng, instance_id, rep, seed
        )

    if cls_name == "corridor_order_reversal":
        return make_corridor_order_reversal(width, height, k, rng, instance_id, rep, seed)

    if cls_name == "bridge_connected_rotating_distractors":
        return make_bridge_connected_rotating_distractors(
            width, height, k, rng, instance_id, rep, seed
        )

    if cls_name == "compressed_goal_single_inversion":
        return make_compressed_goal_single_inversion(
            width, height, k, rng, instance_id, rep, seed
        )

    if cls_name == "one_hole_side_pocket_parity":
        return make_one_hole_side_pocket_parity(
            width, height, k, rng, instance_id, rep, seed
        )

    if cls_name == "fully_occupied_permutation":
        return make_fully_occupied_permutation(width, height, k, rng, instance_id, rep, seed)

    if cls_name == "star_leaf_permutation":
        return make_star_leaf_permutation(width, height, k, rng, instance_id, rep, seed)

    if cls_name == "cycle_non_rotation":
        return make_cycle_non_rotation(width, height, k, rng, instance_id, rep, seed)

    if cls_name == "localized_cycle_unsat":
        return make_localized_cycle_unsat(
            width, height, k, rng, instance_id, rep, seed
        )
    
    if cls_name == "cycle_pair_cross_exchange":
        return make_cycle_pair_cross_exchange(
            width=width,
            height=height,
            k=k,
            rng=rng,
            instance_id=instance_id,
            rep=rep,
            seed=seed,
        )

    if cls_name == "cycle_leaf_cross_exchange":
        return make_cycle_leaf_cross_exchange(
            width=width,
            height=height,
            k=k,
            rng=rng,
            instance_id=instance_id,
            rep=rep,
            seed=seed,
        )


    if cls_name == "localized_large_cycle_non_rotation":
        return make_localized_large_cycle_non_rotation(
            width, height, k, rng, instance_id, rep, seed
        )

    if cls_name == "cycle_leaf_direct_swap":
        return make_cycle_leaf_direct_swap(
            width, height, k, rng, instance_id, rep, seed
        )

    raise ValueError(f"Unknown unsolvable class: {cls_name}")


# ============================================================
# Benchmarking
# ============================================================

def compute_total_expansions(
    algorithm_name: str,
    info: Dict[str, object],
) -> Optional[int]:
    """Return an algorithm-specific aggregate expansion count.

    The components are:
      * CBS / CBS*: CT-node pops + low-level search-state expansions.
      * LaCAM / LaCAM*: high-level iterations + lazy constraint-tree expansions.
      * EPEA*: partial joint-state expansions + operator-selection tree nodes.
      * ODrM*: standard joint-state expansions + operator-decomposition
        intermediate-node expansions, aggregated across recursive searches.

    For EPEA*, ``partial_expansions`` is the conventional search-node metric:
    one count for each accepted OPEN pop. ``operator_nodes_expanded`` records
    the additional partial-assignment nodes traversed by the operator-selection
    function. Their sum is useful as a workload aggregate, while both components
    remain available separately in the detailed results. For ODrM*,
    ``standard_expansions`` counts standard joint-configuration nodes and
    ``intermediate_expansions`` counts operator-decomposition nodes. Both counters
    include work performed by recursive policy searches.

    Expansion units differ between algorithms, so runtime and the individual
    component counters should remain the primary comparison measures.
    """
    if algorithm_name in {"CBS", "CBS*"}:
        high_level = info.get("ct_expansions")
        auxiliary = info.get("low_level_expansions")
    elif algorithm_name in {"LaCAM", "LaCAM*"}:
        high_level = info.get("high_level_iterations")
        auxiliary = info.get("low_level_expansions")
    elif algorithm_name == "EPEA*":
        high_level = info.get("partial_expansions")
        auxiliary = info.get("operator_nodes_expanded")
    elif algorithm_name == "ODrM*":
        high_level = info.get("standard_expansions")
        auxiliary = info.get("intermediate_expansions")
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    if high_level is None and auxiliary is None:
        return None

    return int(high_level or 0) + int(auxiliary or 0)


def run_algorithm(
    instance: dict,
    algorithm_name: str,
    time_limit_sec: float,
) -> dict:
    width = instance["width"]
    height = instance["height"]
    obstacles = {tuple(v) for v in instance["obstacles"]}

    starts = {
        int(a): tuple(v)
        for a, v in instance["starts"].items()
    }

    goals = {
        int(a): tuple(v)
        for a, v in instance["goals"].items()
    }

    graph = grid_graph(width, height, obstacles)

    if algorithm_name == "CBS":
        solver = CBS(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )
    elif algorithm_name == "CBS*":
        solver = CBSStar(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )
    elif algorithm_name == "CBS*v1":
        solver = CBSStar1(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )
    elif algorithm_name == "CBS*v2":
        solver = CBSStar2(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )
    elif algorithm_name == "CBS*v3":
        solver = CBSStar3(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )
    elif algorithm_name in {"LaCAM", "LaCAM*"}:
        solver = LaCAM(
            graph=graph,
            starts=starts,
            goals=goals,
            algorithm=(
                "lacam" if algorithm_name == "LaCAM" else "lacam_star"
            ),
            objective="SOC",
            max_runtime_sec=time_limit_sec,
            seed=instance["seed"] + instance["rep"],
            # Omit use_swap to use the implementation defaults:
            #   LaCAM  -> vanilla PIBT
            #   LaCAM* -> swap-enhanced PIBT
            # To compare only the high-level algorithms, set the same
            # use_swap value explicitly for both variants.
        )
    elif algorithm_name == "EPEA*":
        solver = EPEAStar(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )
    elif algorithm_name == "ODrM*":
        solver = ODrMStar(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    t0 = time.perf_counter()

    try:
        _solution, info = solver.solve()
        runtime = time.perf_counter() - t0
        total_expansions = compute_total_expansions(algorithm_name, info)

        return {
            "instance_id": instance["id"],
            "unsolvable_class": instance["unsolvable_class"],
            "k": instance["num_agents"],
            "rep": instance["rep"],
            "algorithm": algorithm_name,
            "status": info.get("status"),
            "runtime_sec": runtime,
            "ct_expansions": info.get("ct_expansions"),
            "high_level_iterations": info.get("high_level_iterations"),
            "generated": info.get("generated"),
            "merges": info.get("merges", 0),
            "low_level_calls": info.get("low_level_calls"),
            "generator_calls": info.get("generator_calls"),
            "low_level_expansions": info.get("low_level_expansions"),
            "total_expansions": total_expansions,
            "low_level_time_sec": info.get("low_level_time_sec"),
            "root_low_level_expansions": info.get("root_low_level_expansions"),
            "conflict_low_level_expansions": info.get("conflict_low_level_expansions"),
            "merge_low_level_expansions": info.get("merge_low_level_expansions"),
            "max_meta_agent_size": info.get("max_meta_agent_size"),
            "merge_replan_failures": info.get("merge_replan_failures"),
            "rewrites": info.get("rewrites"),
            # EPEA* work counters.  ``partial_expansions`` is its standard
            # search-node expansion count; operator nodes measure OSF work.
            "partial_expansions": info.get("partial_expansions"),
            "full_expansions": info.get("full_expansions"),
            "operator_selection_calls": info.get("operator_selection_calls"),
            "operator_nodes_expanded": info.get("operator_nodes_expanded"),
            "complete_joint_assignments": info.get("complete_joint_assignments"),
            "collision_prunes": info.get("collision_prunes"),
            "successors_generated": info.get("successors_generated"),
            "duplicate_successors": info.get("duplicate_successors"),
            "explored": info.get("explored"),
            "reopened": info.get("reopened"),
            "max_open_size": info.get("max_open_size"),
            # ODrM* counters. Standard + intermediate expansions include all
            # recursive policy searches and form the reported total.
            "standard_expansions": info.get("standard_expansions"),
            "intermediate_expansions": info.get("intermediate_expansions"),
            "top_level_standard_expansions": info.get("top_level_standard_expansions"),
            "top_level_intermediate_expansions": info.get("top_level_intermediate_expansions"),
            "unique_standard_states_expanded": info.get("unique_standard_states_expanded"),
            "generated_standard_states": info.get("generated_standard_states"),
            "generated_intermediate_nodes": info.get("generated_intermediate_nodes"),
            "recursive_calls": info.get("recursive_calls"),
            "policy_searches": info.get("policy_searches"),
            "policy_cache_hits": info.get("policy_cache_hits"),
            "policy_cache_misses": info.get("policy_cache_misses"),
            "max_recursion_depth": info.get("max_recursion_depth"),
            "decoupled_standard_expansions": info.get("decoupled_standard_expansions"),
            "subdimensional_standard_expansions": info.get("subdimensional_standard_expansions"),
            "full_joint_standard_expansions": info.get("full_joint_standard_expansions"),
            "backprop_calls": info.get("backprop_calls"),
            "collision_group_updates": info.get("collision_group_updates"),
            "backpropagated_records": info.get("backpropagated_records"),
            "max_collision_group_size": info.get("max_collision_group_size"),
            "optimal": info.get("optimal"),
            "final_cost": info.get("final_cost"),
            "error": "",
        }

    except Exception as e:
        runtime = time.perf_counter() - t0

        return {
            "instance_id": instance["id"],
            "unsolvable_class": instance["unsolvable_class"],
            "k": instance["num_agents"],
            "rep": instance["rep"],
            "algorithm": algorithm_name,
            "status": "error",
            "runtime_sec": runtime,
            "ct_expansions": None,
            "high_level_iterations": None,
            "generated": None,
            "merges": None,
            "low_level_calls": None,
            "generator_calls": None,
            "low_level_expansions": None,
            "total_expansions": None,
            "low_level_time_sec": None,
            "root_low_level_expansions": None,
            "conflict_low_level_expansions": None,
            "merge_low_level_expansions": None,
            "max_meta_agent_size": None,
            "merge_replan_failures": None,
            "rewrites": None,
            "partial_expansions": None,
            "full_expansions": None,
            "operator_selection_calls": None,
            "operator_nodes_expanded": None,
            "complete_joint_assignments": None,
            "collision_prunes": None,
            "successors_generated": None,
            "duplicate_successors": None,
            "explored": None,
            "reopened": None,
            "max_open_size": None,
            "standard_expansions": None,
            "intermediate_expansions": None,
            "top_level_standard_expansions": None,
            "top_level_intermediate_expansions": None,
            "unique_standard_states_expanded": None,
            "generated_standard_states": None,
            "generated_intermediate_nodes": None,
            "recursive_calls": None,
            "policy_searches": None,
            "policy_cache_hits": None,
            "policy_cache_misses": None,
            "max_recursion_depth": None,
            "decoupled_standard_expansions": None,
            "subdimensional_standard_expansions": None,
            "full_joint_standard_expansions": None,
            "backprop_calls": None,
            "collision_group_updates": None,
            "backpropagated_records": None,
            "max_collision_group_size": None,
            "optimal": None,
            "final_cost": None,
            "error": repr(e),
        }


# ============================================================
# Saving and summarizing
# ============================================================

def save_instances(instances: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "instances": instances,
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_detailed_results(results: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not results:
        return

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


def median_ignore_none(values: List[Optional[float]]) -> Optional[float]:
    values = sorted(v for v in values if v is not None)

    if not values:
        return None

    midpoint = len(values) // 2

    if len(values) % 2 == 1:
        return values[midpoint]

    return (values[midpoint - 1] + values[midpoint]) / 2


def mean_ignore_none(values: List[Optional[float]]) -> Optional[float]:
    values = [
        v for v in values
        if v is not None
    ]

    if not values:
        return None

    return sum(values) / len(values)


def format_run_statuses(rows: List[dict]) -> str:
    """Return every run status in repetition order for one algorithm.

    Example:
        rep0:status=no_solution; rep1:status=timeout
    """
    ordered_rows = sorted(
        rows,
        key=lambda row: (
            row.get("rep", -1),
            row.get("instance_id", ""),
        ),
    )

    return "; ".join(
        f"rep{row.get('rep', '?')}:status={row.get('status', 'unknown')}"
        for row in ordered_rows
    )


def summarize_results(results: List[dict]) -> List[dict]:
    """
    Produce one row per (unsolvable_class, k), averaged over repetitions.
    """
    groups = {}

    for row in results:
        key = (row["unsolvable_class"], row["k"])
        groups.setdefault(key, []).append(row)

    summary_rows = []

    for (cls_name, k), rows in sorted(groups.items()):
        cbs_rows = [
            r for r in rows
            if r["algorithm"] == "CBS"
        ]

        complete_rows = [
            r for r in rows
            if r["algorithm"] == "CBS*"
        ]

        lacam_rows = [
            r for r in rows
            if r["algorithm"] == "LaCAM"
        ]

        lacam_star_rows = [
            r for r in rows
            if r["algorithm"] == "LaCAM*"
        ]

        epea_star_rows = [
            r for r in rows
            if r["algorithm"] == "EPEA*"
        ]

        odrm_star_rows = [
            r for r in rows
            if r["algorithm"] == "ODrM*"
        ]

        complete_by_instance = {
            r["instance_id"]: r
            for r in complete_rows
        }
        odrm_by_instance = {
            r["instance_id"]: r
            for r in odrm_star_rows
        }

        paired_ratios = []
        cbs_star_wins = 0
        odrm_star_wins = 0
        ties = 0

        for instance_id in sorted(
            set(complete_by_instance).intersection(odrm_by_instance)
        ):
            cbs_row = complete_by_instance[instance_id]
            odrm_row = odrm_by_instance[instance_id]
            cbs_time = cbs_row.get("runtime_sec")
            odrm_time = odrm_row.get("runtime_sec")

            if cbs_time is None or odrm_time is None or cbs_time <= 0:
                continue

            ratio = odrm_time / cbs_time
            paired_ratios.append(ratio)

            if ratio > 1.05:
                cbs_star_wins += 1
            elif ratio < 1 / 1.05:
                odrm_star_wins += 1
            else:
                ties += 1

        summary_rows.append({
            "unsolvable_class": cls_name,
            "k": k,
            "CBS statuses": format_run_statuses(cbs_rows),
            "CBS* statuses": format_run_statuses(complete_rows),
            "LaCAM statuses": format_run_statuses(lacam_rows),
            "LaCAM* statuses": format_run_statuses(lacam_star_rows),
            "EPEA* statuses": format_run_statuses(epea_star_rows),
            "ODrM* statuses": format_run_statuses(odrm_star_rows),
            "ODrM*/CBS* median runtime ratio": median_ignore_none(paired_ratios),
            "CBS* paired wins": cbs_star_wins,
            "ODrM* paired wins": odrm_star_wins,
            "paired ties": ties,
            "CBS* timeouts": sum(r.get("status") == "timeout" for r in complete_rows),
            "ODrM* timeouts": sum(r.get("status") == "timeout" for r in odrm_star_rows),
            "CBS runtime": mean_ignore_none(
                [r["runtime_sec"] for r in cbs_rows]
            ),
            "CBS nodes expanded": mean_ignore_none(
                [r["ct_expansions"] for r in cbs_rows]
            ),
            "CBS total expansions": mean_ignore_none(
                [r["total_expansions"] for r in cbs_rows]
            ),
            "CBS* runtime": mean_ignore_none(
                [r["runtime_sec"] for r in complete_rows]
            ),
            "CBS* CT expansions": mean_ignore_none(
                [r["ct_expansions"] for r in complete_rows]
            ),
            "CBS* low-level expansions": mean_ignore_none(
                [r["low_level_expansions"] for r in complete_rows]
            ),
            "CBS* total expansions": mean_ignore_none(
                [r["total_expansions"] for r in complete_rows]
            ),
            "CBS* merge-search expansions": mean_ignore_none(
                [r["merge_low_level_expansions"] for r in complete_rows]
            ),
            "CBS* max meta-agent size": mean_ignore_none(
                [r["max_meta_agent_size"] for r in complete_rows]
            ),
            "LaCAM runtime": mean_ignore_none(
                [r["runtime_sec"] for r in lacam_rows]
            ),
            "LaCAM high-level iterations": mean_ignore_none(
                [r["high_level_iterations"] for r in lacam_rows]
            ),
            "LaCAM total expansions": mean_ignore_none(
                [r["total_expansions"] for r in lacam_rows]
            ),
            "LaCAM* runtime": mean_ignore_none(
                [r["runtime_sec"] for r in lacam_star_rows]
            ),
            "LaCAM* high-level iterations": mean_ignore_none(
                [r["high_level_iterations"] for r in lacam_star_rows]
            ),
            "LaCAM* total expansions": mean_ignore_none(
                [r["total_expansions"] for r in lacam_star_rows]
            ),
            "EPEA* runtime": mean_ignore_none(
                [r["runtime_sec"] for r in epea_star_rows]
            ),
            "EPEA* partial expansions": mean_ignore_none(
                [r["partial_expansions"] for r in epea_star_rows]
            ),
            "EPEA* full expansions": mean_ignore_none(
                [r["full_expansions"] for r in epea_star_rows]
            ),
            "EPEA* operator nodes expanded": mean_ignore_none(
                [r["operator_nodes_expanded"] for r in epea_star_rows]
            ),
            "EPEA* total expansions": mean_ignore_none(
                [r["total_expansions"] for r in epea_star_rows]
            ),
            "EPEA* generated configurations": mean_ignore_none(
                [r["generated"] for r in epea_star_rows]
            ),
            "ODrM* runtime": mean_ignore_none(
                [r["runtime_sec"] for r in odrm_star_rows]
            ),
            "ODrM* standard expansions": mean_ignore_none(
                [r["standard_expansions"] for r in odrm_star_rows]
            ),
            "ODrM* intermediate expansions": mean_ignore_none(
                [r["intermediate_expansions"] for r in odrm_star_rows]
            ),
            "ODrM* total expansions": mean_ignore_none(
                [r["total_expansions"] for r in odrm_star_rows]
            ),
            "ODrM* generated standard states": mean_ignore_none(
                [r["generated_standard_states"] for r in odrm_star_rows]
            ),
            "ODrM* recursive calls": mean_ignore_none(
                [r["recursive_calls"] for r in odrm_star_rows]
            ),
            "ODrM* policy cache hits": mean_ignore_none(
                [r["policy_cache_hits"] for r in odrm_star_rows]
            ),
            "ODrM* collision-group updates": mean_ignore_none(
                [r["collision_group_updates"] for r in odrm_star_rows]
            ),
            "ODrM* max collision-group size": mean_ignore_none(
                [r["max_collision_group_size"] for r in odrm_star_rows]
            ),
        })

    return summary_rows


def save_summary_results(results: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    summary_rows = summarize_results(results)

    if not summary_rows:
        return

    fieldnames = [
        "unsolvable_class",
        "k",
        "CBS statuses",
        "CBS* statuses",
        "LaCAM statuses",
        "LaCAM* statuses",
        "EPEA* statuses",
        "ODrM* statuses",
        "ODrM*/CBS* median runtime ratio",
        "CBS* paired wins",
        "ODrM* paired wins",
        "paired ties",
        "CBS* timeouts",
        "ODrM* timeouts",
        "CBS runtime",
        "CBS nodes expanded",
        "CBS total expansions",
        "CBS* runtime",
        "CBS* CT expansions",
        "CBS* low-level expansions",
        "CBS* total expansions",
        "CBS* merge-search expansions",
        "CBS* max meta-agent size",
        "LaCAM runtime",
        "LaCAM high-level iterations",
        "LaCAM total expansions",
        "LaCAM* runtime",
        "LaCAM* high-level iterations",
        "LaCAM* total expansions",
        "EPEA* runtime",
        "EPEA* partial expansions",
        "EPEA* full expansions",
        "EPEA* operator nodes expanded",
        "EPEA* total expansions",
        "EPEA* generated configurations",
        "ODrM* runtime",
        "ODrM* standard expansions",
        "ODrM* intermediate expansions",
        "ODrM* total expansions",
        "ODrM* generated standard states",
        "ODrM* recursive calls",
        "ODrM* policy cache hits",
        "ODrM* collision-group updates",
        "ODrM* max collision-group size",
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

def add_timestamp_to_path(path: Path, timestamp: str) -> Path:
    """
    Add timestamp before the file extension.

    Example:
        results.csv -> results_20260713_001530.csv
    """
    return path.with_name(f"{path.stem}_{timestamp}{path.suffix}")

# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--height", type=int, default=10)
    #parser.add_argument("--width", type=int, default=15)
    #parser.add_argument("--height", type=int, default=15)

    parser.add_argument("--k_min", type=int, default=5)
    #parser.add_argument("--k_max", type=int, default=40)
    parser.add_argument("--k_max", type=int, default=40)
    parser.add_argument("--k_step", type=int, default=5)

    parser.add_argument("--reps", type=int, default=5)
    #parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--time_limit", type=float, default=30.0)
    #parser.add_argument("--time_limit", type=float, default=60.0)

    parser.add_argument(
        "--classes",
        nargs="+",
        default=UNSOLVABLE_CLASSES,
        choices=UNSOLVABLE_CLASSES,
    )

    parser.add_argument(
        "--instances_out",
        type=Path,
        default=Path("data/unsolvable_instances.json"),
    )

    parser.add_argument(
        "--results_out",
        type=Path,
        default=Path("results/unsolvable_benchmark_summary.csv"),
        help="Summary CSV averaged over repetitions.",
    )

    parser.add_argument(
        "--detailed_results_out",
        type=Path,
        default=Path("results/unsolvable_benchmark_detailed.csv"),
        help="Detailed per-instance, per-algorithm results CSV.",
    )

    parser.add_argument(
        "--generate_only",
        action="store_true",
        help="Generate the instances but do not run CBS or CBS*.",
    )

    args = parser.parse_args()

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.results_out = add_timestamp_to_path(args.results_out, run_timestamp)
    args.detailed_results_out = add_timestamp_to_path(
        args.detailed_results_out,
        run_timestamp,
    )

    if args.width != 10 or args.height != 10:
        print(
            "Warning: this script is designed for the default 10x10 grid. "
            "Other sizes may fail for some classes because auto-resize is disabled."
        )

    rng = random.Random(args.seed)

    k_values = list(range(args.k_min, args.k_max + 1, args.k_step))

    instances: List[dict] = []
    results: List[dict] = []

    for cls_name in args.classes:
        for k in k_values:
            for rep in range(args.reps):
                instance_id = f"{cls_name}_k{k}_rep{rep}"

                instance = generate_unsolvable_instance(
                    cls_name=cls_name,
                    width=args.width,
                    height=args.height,
                    k=k,
                    rng=rng,
                    instance_id=instance_id,
                    rep=rep,
                    seed=args.seed,
                )

                instances.append(instance)

                print(f"Generated {instance_id}")

                if args.generate_only:
                    continue

                for algorithm_name in [                    
                    #"CBS",
                    "CBS*",
                    #"LaCAM",
                    "LaCAM*",
                    "EPEA*",
                    "ODrM*",
                ]:
                    row = run_algorithm(
                        instance=instance,
                        algorithm_name=algorithm_name,
                        time_limit_sec=args.time_limit,
                    )

                    results.append(row)

                    runtime = row["runtime_sec"]
                    runtime_str = f"{runtime:.4f}s" if runtime is not None else "NA"

                    if algorithm_name == "CBS*":
                        print(
                            f"  {algorithm_name:12s} | "
                            f"status={row['status']:11s} | "
                            f"time={runtime_str:>10s} | "
                            f"total_exp={row['total_expansions']} | "
                            f"ct_exp={row['ct_expansions']} | "
                            f"ll_exp={row['low_level_expansions']} | "
                            f"merge_exp={row['merge_low_level_expansions']} | "
                            f"max_ma={row['max_meta_agent_size']}"
                        )
                    elif algorithm_name == "CBS":
                        print(
                            f"  {algorithm_name:12s} | "
                            f"status={row['status']:11s} | "
                            f"time={runtime_str:>10s} | "
                            f"total_exp={row['total_expansions']} | "
                            f"ct_exp={row['ct_expansions']} | "
                            f"ll_calls={row['low_level_calls']} | "
                            f"ll_exp={row['low_level_expansions']}"
                        )
                    elif algorithm_name == "EPEA*":
                        print(
                            f"  {algorithm_name:12s} | "
                            f"status={row['status']:11s} | "
                            f"time={runtime_str:>10s} | "
                            f"total_exp={row['total_expansions']} | "
                            f"partial_exp={row['partial_expansions']} | "
                            f"osf_nodes={row['operator_nodes_expanded']} | "
                            f"succ={row['successors_generated']} | "
                            f"configs={row['generated']}"
                        )
                    elif algorithm_name == "ODrM*":
                        print(
                            f"  {algorithm_name:12s} | "
                            f"status={row['status']:11s} | "
                            f"time={runtime_str:>10s} | "
                            f"total_exp={row['total_expansions']} | "
                            f"std_exp={row['standard_expansions']} | "
                            f"od_exp={row['intermediate_expansions']} | "
                            f"recursive={row['recursive_calls']} | "
                            f"c_updates={row['collision_group_updates']} | "
                            f"max_c={row['max_collision_group_size']}"
                        )
                    else:
                        print(
                            f"  {algorithm_name:12s} | "
                            f"status={row['status']:11s} | "
                            f"time={runtime_str:>10s} | "
                            f"total_exp={row['total_expansions']} | "
                            f"hl_iter={row['high_level_iterations']} | "
                            f"lazy_exp={row['low_level_expansions']} | "
                            f"generator_calls={row['generator_calls']} | "
                            f"configs={row['generated']}"
                        )

                    if row["status"] == "error":
                        print(f"    error: {row['error']}")

    save_instances(instances, args.instances_out)
    print(f"\nSaved {len(instances)} instances to {args.instances_out}")

    if not args.generate_only:
        save_detailed_results(results, args.detailed_results_out)
        save_summary_results(results, args.results_out)

        print(f"Saved detailed benchmark rows to {args.detailed_results_out}")
        print(f"Saved summarized benchmark results to {args.results_out}")


if __name__ == "__main__":
    main()