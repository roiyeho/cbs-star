"""Reproducible benchmark for six unsolvable MAPF instance classes.

Edit CONFIG below to configure the benchmark. Run this script without
command-line arguments. Instance generation uses one private pseudorandom
stream, and every randomized solver receives the same configured seed
(default: 0). Results are written incrementally after each solver run.
Corridor order reversal remains available as an optional stress test.
"""

from __future__ import annotations

import csv
import math
import json
import hashlib
import itertools
import sys
import random
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from cbs import CBS
from cbs_star import CBSStar
from mapf_algos.lacam import LaCAM
from mapf_algos.epea_star import EPEAStar
from mapf_algos.odrm_star import ODrMStar


Vertex = Tuple[int, int]

SCRIPT_DIR = Path(__file__).resolve().parent

# Default evaluation suite (six classes).
UNSOLVABLE_CLASSES = [
    "corridor_swap",
    "capacity_limited_passing_bay",
    "scalable_cycle_transposition",
    "localized_cycle_transposition",
    "cycle_leaf_swap",
    "star_leaf_permutation",
]

AVAILABLE_CLASSES = UNSOLVABLE_CLASSES + ["corridor_order_reversal"]

ALGORITHMS = [
    "CBS*",
    "LaCAM*",
    "EPEA*",
    "ODrM*",
]

# ============================================================
# Benchmark configuration
# ============================================================

CONFIG = {
    "width": 10,
    "height": 10,
    "classes": UNSOLVABLE_CLASSES.copy(),
    "agent_counts": list(range(5, 41, 5)),
    "reps": 20,
    "algorithms": ALGORITHMS.copy(),
    "time_limit": 30.0,
    "seed": 0,
    "objective": "sum_of_loss",
    "instances_out": SCRIPT_DIR / "results" / "unsolvable_instances.json",
    "detailed_results_out": SCRIPT_DIR / "results" / "unsolvable_benchmark_detailed.csv",
    "summary_results_out": SCRIPT_DIR / "results" / "unsolvable_benchmark_summary.csv",
    "generate_only": False,
    # False creates timestamped output files; True uses the exact paths above.
    "no_timestamp": False,
}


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

    available = sorted(all_cells(width, height) - forbidden)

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

def make_capacity_limited_passing_bay(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """Five-agent dead-end corridor with a capacity-limited passing bay.

    The core is a five-cell corridor (positions 1 through 5) attached to
    a junction at position 0 with two additional leaf vertices. Agents
    1 through 5 occupy the corridor; agents 4 and 5 exchange goals and
    the other three retain their starts. The three cells outside the
    corridor cannot accommodate the four agents ahead of agent 5, so
    the required reversal is impossible. Isolated stationary distractors
    increase the total agent count without altering the unsolvable core.

    Enumerate all orientations and translations that leave sufficient
    space for isolated bystanders. Sample placements and distractors
    using the shared environment random-number stream.
    """
    if k < 5:
        raise ValueError("capacity_limited_passing_bay requires k >= 5")

    core = {(0, -1), (0, 0), (0, 1)} | {(i, 0) for i in range(1, 6)}
    options = []
    for swap, sx, sy in itertools.product((False, True), (-1, 1), (-1, 1)):
        def orient(v: Vertex) -> Vertex:
            x, y = v if not swap else (v[1], v[0])
            return sx * x, sy * y

        oriented = {orient(v) for v in core}
        min_x = min(x for x, _ in oriented)
        max_x = max(x for x, _ in oriented)
        min_y = min(y for _, y in oriented)
        max_y = max(y for _, y in oriented)

        for dx in range(-min_x, width - max_x):
            for dy in range(-min_y, height - max_y):
                mapping = {
                    v: (orient(v)[0] + dx, orient(v)[1] + dy)
                    for v in core
                }
                free = set(mapping.values())
                forbidden = free | {u for v in free for u in neighbors4(v)}
                available = sorted(all_cells(width, height) - forbidden)
                # Use a single checkerboard parity, exactly as in the pilot.
                candidates = max(
                    ([v for v in available if sum(v) % 2 == p] for p in (0, 1)),
                    key=len,
                )
                if len(candidates) >= k - 5:
                    options.append((mapping, candidates))

    if not options:
        raise ValueError(
            f"No capacity-limited passing bay with {k} agents fits "
            f"on a {width}x{height} grid"
        )

    mapping, candidates = rng.choice(options)
    rng.shuffle(candidates)
    free = set(mapping.values())
    starts = {a: mapping[(a, 0)] for a in range(1, 6)}
    goals = dict(starts)
    goals[4], goals[5] = goals[5], goals[4]

    for a, v in enumerate(candidates[:k - 5], start=6):
        free.add(v)
        starts[a] = goals[a] = v

    return make_instance_dict(
        instance_id=instance_id,
        cls_name="capacity_limited_passing_bay",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=list(range(1, 6)),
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

def make_localized_cycle_transposition(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """Localized cycle transposition with a four-agent unsolvable core.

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
            f"localized_cycle_transposition requires k >= {core_size}"
        )

    if width < 2:
        raise ValueError(
            "localized_cycle_transposition requires width >= 2 so distractors can move"
        )

    if height < 4:
        raise ValueError(
            "localized_cycle_transposition requires height >= 4"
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
            "localized_cycle_transposition has no room for distractor lanes; "
            "increase height"
        )

    # If a lane contains m agents and all are shifted by d cells, then
    # m + d <= width. Requiring each distractor to move at least one step gives
    # a capacity of width - 1 agents per lane.
    capacity_per_lane = width - 1
    total_capacity = len(lane_rows) * capacity_per_lane

    if num_distractors > total_capacity:
        raise ValueError(
            f"localized_cycle_transposition with k={k} needs room for "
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
        cls_name="localized_cycle_transposition",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )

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

def make_scalable_cycle_transposition(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """Scalable cycle transposition on a fully occupied cycle.

    The goal assignment swaps two adjacent agents and is therefore not a
    cyclic rotation. If k is odd, the cycle contains k-1 agents and the
    remaining agent is an isolated bystander.
    """
    if k < 5:
        raise ValueError("scalable_cycle_transposition requires k >= 5")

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
        cls_name="scalable_cycle_transposition",
        width=width,
        height=height,
        free=free,
        starts=starts,
        goals=goals,
        rep=rep,
        seed=seed,
        core_agents=core_agents,
    )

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

def make_cycle_leaf_swap(
    width: int,
    height: int,
    k: int,
    rng: random.Random,
    instance_id: str,
    rep: int,
    seed: int,
) -> dict:
    """Cycle--leaf swap with a five-agent core and mobile distractors.

    The agent at the cycle-side bridge endpoint swaps goals with the leaf
    agent. The fully occupied bridge cannot be traversed by a legal simultaneous
    cycle rotation, so the instance is unsolvable.
    """
    if k < 5 or k > 40:
        raise ValueError("cycle_leaf_swap requires 5 <= k <= 40")

    if width < 10 or height < 10:
        raise ValueError("cycle_leaf_swap requires at least 10x10")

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
        cls_name="cycle_leaf_swap",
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
) -> dict:
    generators = {
        "corridor_swap": make_corridor_swap,
        "capacity_limited_passing_bay": make_capacity_limited_passing_bay,
        "corridor_order_reversal": make_corridor_order_reversal,
        "scalable_cycle_transposition": make_scalable_cycle_transposition,
        "localized_cycle_transposition": make_localized_cycle_transposition,
        "cycle_leaf_swap": make_cycle_leaf_swap,
        "star_leaf_permutation": make_star_leaf_permutation,
    }

    try:
        generator = generators[cls_name]
    except KeyError as exc:
        raise ValueError(f"Unknown unsolvable class: {cls_name}") from exc

    return generator(
        width=width,
        height=height,
        k=k,
        rng=rng,
        instance_id=instance_id,
        rep=rep,
        seed=CONFIG["seed"],
    )


# ============================================================
# Solver dispatch and benchmarking
# ============================================================

def compute_total_expansions(
    algorithm_name: str,
    info: Dict[str, object],
) -> Optional[int]:
    if algorithm_name in {"CBS", "CBS*"}:
        first = info.get("ct_expansions")
        second = info.get("low_level_expansions")
    elif algorithm_name in {"LaCAM", "LaCAM*"}:
        first = info.get("high_level_iterations")
        second = info.get("low_level_expansions")
    elif algorithm_name == "EPEA*":
        first = info.get("partial_expansions")
        second = info.get("operator_nodes_expanded")
    elif algorithm_name == "ODrM*":
        first = info.get("standard_expansions")
        second = info.get("intermediate_expansions")
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    if first is None and second is None:
        return None
    return int(first or 0) + int(second or 0)


def build_solver(
    algorithm_name: str,
    graph: Dict[Vertex, List[Vertex]],
    starts: Dict[int, Vertex],
    goals: Dict[int, Vertex],
    time_limit_sec: float,
):
    """Construct one solver with the fixed benchmark configuration."""
    # Reset the global RNG too, in case an implementation uses it internally.
    # LaCAM additionally receives its own explicit private seed below.
    random.seed(CONFIG["seed"])

    common = {
        "graph": graph,
        "starts": starts,
        "goals": goals,
        "objective": CONFIG["objective"],
        "max_runtime_sec": time_limit_sec,
    }

    if algorithm_name == "CBS":
        return CBS(**common)
    if algorithm_name == "CBS*":
        return CBSStar(**common)
    if algorithm_name in {"LaCAM", "LaCAM*"}:
        return LaCAM(
            **common,
            algorithm="lacam" if algorithm_name == "LaCAM" else "lacam_star",
            seed=CONFIG["seed"],
        )
    if algorithm_name == "EPEA*":
        return EPEAStar(**common)
    if algorithm_name == "ODrM*":
        return ODrMStar(**common)

    raise ValueError(f"Unknown algorithm: {algorithm_name}")


def run_algorithm(
    instance: dict,
    algorithm_name: str,
    time_limit_sec: float,
) -> dict:
    obstacles = {tuple(v) for v in instance["obstacles"]}
    starts = {int(a): tuple(v) for a, v in instance["starts"].items()}
    goals = {int(a): tuple(v) for a, v in instance["goals"].items()}
    graph = grid_graph(instance["width"], instance["height"], obstacles)

    started = time.perf_counter()
    try:
        solver = build_solver(
            algorithm_name=algorithm_name,
            graph=graph,
            starts=starts,
            goals=goals,
            time_limit_sec=time_limit_sec,
        )
        initialization_sec = time.perf_counter() - started
        remaining = time_limit_sec - initialization_sec
        if remaining > 0:
            solver.max_runtime_sec = remaining
            solution, info = solver.solve()
        else:
            solution, info = None, {"status": "timeout"}
        runtime = time.perf_counter() - started
        solver_status = info.get("status")
        status = solver_status
        if runtime >= time_limit_sec or solver_status in {"timeout", "solution_t", "solution_timeout", "timeout_with_incumbent"} or info.get("timed_out") is True:
            status = "timeout"
        if solution is not None:
            raise ValueError("Solver returned a path for an instance constructed to be unsolvable")
        if status not in {"timeout", "no_solution", "no_solution_at_root"}:
            raise ValueError(f"Unexpected solver status: {solver_status}")
        proved = status in {"no_solution", "no_solution_at_root"}
        if proved and info.get("optimal") is not True:
            # CBS root failure is also an exact infeasibility certificate.
            if not (algorithm_name == "CBS" and status == "no_solution_at_root"):
                raise ValueError("Infeasibility was not certified")

        row = {
            "instance_id": instance["id"],
            "unsolvable_class": instance["unsolvable_class"],
            "k": instance["num_agents"],
            "rep": instance["rep"],
            "environment_seed": CONFIG["seed"],
            "solver_seed": CONFIG["seed"],
            "objective": CONFIG["objective"],
            "algorithm": algorithm_name,
            "status": status,
            "solver_status": solver_status,
            "solved": False,
            "completed": proved,
            "infeasibility_proved": proved,
            "time_limit_sec": time_limit_sec,
            "runtime_sec": runtime,
            "initialization_sec": initialization_sec,
            "capped_runtime_sec": runtime if proved else time_limit_sec,
            "ct_expansions": info.get("ct_expansions"),
            "high_level_iterations": info.get("high_level_iterations"),
            "generated": info.get("generated"),
            "merges": info.get("merges", 0),
            "low_level_calls": info.get("low_level_calls"),
            "generator_calls": info.get("generator_calls"),
            "low_level_expansions": info.get("low_level_expansions"),
            "low_level_time_sec": info.get("low_level_time_sec"),
            "root_low_level_expansions": info.get("root_low_level_expansions"),
            "conflict_low_level_expansions": info.get("conflict_low_level_expansions"),
            "merge_low_level_expansions": info.get("merge_low_level_expansions"),
            "max_meta_agent_size": info.get("max_meta_agent_size"),
            "merge_replan_failures": info.get("merge_replan_failures"),
            "rewrites": info.get("rewrites"),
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
        row["total_expansions"] = compute_total_expansions(algorithm_name, info)
        return row

    except Exception as exc:
        runtime = time.perf_counter() - started
        return {
            "instance_id": instance["id"],
            "unsolvable_class": instance["unsolvable_class"],
            "k": instance["num_agents"],
            "rep": instance["rep"],
            "environment_seed": CONFIG["seed"],
            "solver_seed": CONFIG["seed"],
            "objective": CONFIG["objective"],
            "algorithm": algorithm_name,
            "status": "error",
            "solver_status": "error",
            "solved": False,
            "completed": False,
            "infeasibility_proved": False,
            "time_limit_sec": time_limit_sec,
            "runtime_sec": runtime,
            "initialization_sec": None,
            "capped_runtime_sec": time_limit_sec,
            "ct_expansions": None,
            "high_level_iterations": None,
            "generated": None,
            "merges": None,
            "low_level_calls": None,
            "generator_calls": None,
            "low_level_expansions": None,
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
            "total_expansions": None,
            "error": repr(exc),
        }


# ============================================================
# Saving and summarizing
# ============================================================

def write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def write_csv(rows: Sequence[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_ignore_none(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def format_run_statuses(rows: Sequence[dict]) -> str:
    ordered = sorted(rows, key=lambda row: (row["rep"], row["instance_id"]))
    return "; ".join(
        f"rep{row['rep']}:status={row.get('status', 'unknown')}"
        for row in ordered
    )


def summarize_results(results: Sequence[dict]) -> List[dict]:
    grouped: Dict[Tuple[str, int, str], List[dict]] = {}
    for row in results:
        key = (row["unsolvable_class"], row["k"], row["algorithm"])
        grouped.setdefault(key, []).append(row)

    summary: List[dict] = []
    class_k_pairs = sorted({(row["unsolvable_class"], row["k"]) for row in results})

    for cls_name, k in class_k_pairs:
        out = {"unsolvable_class": cls_name, "k": k}
        for algorithm in ALGORITHMS:
            rows = grouped.get((cls_name, k, algorithm), [])
            prefix = algorithm
            out[f"{prefix} statuses"] = format_run_statuses(rows)
            out[f"{prefix} runs"] = len(rows)
            out[f"{prefix} timeouts"] = sum(
                "timeout" in str(row.get("status", "")).lower() for row in rows
            )
            out[f"{prefix} errors"] = sum(row.get("status") == "error" for row in rows)
            out[f"{prefix} completed"] = sum(row.get("completed", False) for row in rows)
            out[f"{prefix} mean runtime"] = mean_ignore_none(
                [row.get("capped_runtime_sec") for row in rows]
            )
            out[f"{prefix} mean total expansions"] = mean_ignore_none(
                [row.get("total_expansions") for row in rows]
            )
            out[f"{prefix} mean final cost"] = mean_ignore_none(
                [row.get("final_cost") for row in rows]
            )

        cbs_star_rows = grouped.get((cls_name, k, "CBS*"), [])
        out["CBS* mean CT expansions"] = mean_ignore_none(
            [row.get("ct_expansions") for row in cbs_star_rows]
        )
        out["CBS* mean low-level expansions"] = mean_ignore_none(
            [row.get("low_level_expansions") for row in cbs_star_rows]
        )
        out["CBS* mean merge-search expansions"] = mean_ignore_none(
            [row.get("merge_low_level_expansions") for row in cbs_star_rows]
        )
        out["CBS* mean max meta-agent size"] = mean_ignore_none(
            [row.get("max_meta_agent_size") for row in cbs_star_rows]
        )
        summary.append(out)

    return summary


def add_timestamp(path: Path, timestamp: str) -> Path:
    return path.with_name(f"{path.stem}_{timestamp}{path.suffix}")


def print_result(row: dict) -> None:
    runtime = row.get("runtime_sec")
    runtime_text = f"{runtime:.4f}s" if isinstance(runtime, (int, float)) else "NA"
    print(
        f"  {row['algorithm']:8s} | status={str(row['status']):12s} | "
        f"time={runtime_text:>10s} | final_cost={row.get('final_cost')} | "
        f"total_exp={row.get('total_expansions')}"
    )
    if row.get("status") == "error":
        print(f"    error: {row.get('error')}")


# ============================================================
# Main
# ============================================================

def generate_benchmark_instances(
    classes: Sequence[str],
    width: int,
    height: int,
    k_values: Sequence[int],
    reps: int,
) -> List[dict]:
    """Generate selected instances from a single seeded environment stream."""
    environment_rng = random.Random(CONFIG["seed"])
    instances: List[dict] = []
    for cls_name in classes:
        for k in k_values:
            for rep in range(reps):
                instances.append(generate_unsolvable_instance(
                    cls_name=cls_name,
                    width=width,
                    height=height,
                    k=k,
                    rng=environment_rng,
                    instance_id=f"{cls_name}_k{k}_rep{rep}",
                    rep=rep,
                ))
    return instances


def main() -> None:
    if CONFIG["width"] != 10 or CONFIG["height"] != 10:
        print(
            "Warning: the six generators were designed for 10x10 maps; "
            "other sizes may not support every configured k."
        )

    if CONFIG["width"] <= 0 or CONFIG["height"] <= 0:
        raise ValueError("Grid dimensions must be positive")
    if not CONFIG["agent_counts"] or any(
        not isinstance(k, int) or k <= 0 for k in CONFIG["agent_counts"]
    ):
        raise ValueError("agent_counts must contain positive integers")
    if len(set(CONFIG["agent_counts"])) != len(CONFIG["agent_counts"]):
        raise ValueError("agent_counts must not contain duplicates")
    if CONFIG["reps"] <= 0:
        raise ValueError("reps must be positive")
    if not math.isfinite(CONFIG["time_limit"]) or CONFIG["time_limit"] <= 0:
        raise ValueError("time_limit must be positive")

    # De-duplicate class selections while respecting their configured order.
    classes = list(dict.fromkeys(CONFIG["classes"]))
    if not classes or any(name not in AVAILABLE_CLASSES for name in classes):
        raise ValueError(f"classes must be selected from {AVAILABLE_CLASSES}")
    algorithms = list(dict.fromkeys(CONFIG["algorithms"]))
    if not algorithms or any(name not in ALGORITHMS for name in algorithms):
        raise ValueError(f"algorithms must be selected from {ALGORITHMS}")
    k_values = list(CONFIG["agent_counts"])
    instances = generate_benchmark_instances(
        classes, CONFIG["width"], CONFIG["height"], k_values, CONFIG["reps"]
    )
    for instance in instances:
        print(f"Generated {instance['id']}")

    instance_payload = {
        "benchmark": "unsolvable MAPF benchmark",
        "benchmark_protocol_version": 3,
        "classes": classes,
        "environment_seed": CONFIG["seed"],
        "solver_seed": CONFIG["seed"],
        "objective": CONFIG["objective"],
        "width": CONFIG["width"],
        "height": CONFIG["height"],
        "k_values": k_values,
        "repetitions": CONFIG["reps"],
        "instance_generation_order": "selected class, then k, then repetition",
        "instances": instances,
    }
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    instances_out = Path(CONFIG["instances_out"])
    instance_path = instances_out if CONFIG["no_timestamp"] else add_timestamp(instances_out, timestamp)
    source_files = ["cbs.py", "cbs_star.py", "mapf_algos/lacam.py", "mapf_algos/epea_star.py", "mapf_algos/odrm_star.py", "unsolvable_benchmark.py"]
    root = SCRIPT_DIR
    instance_payload.update(
        algorithms=algorithms, time_limit_sec=CONFIG["time_limit"],
        python_version=sys.version,
        source_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in source_files},
    )
    write_json(instance_payload, instance_path)
    print(f"\nSaved {len(instances)} instances to {instance_path}")

    if CONFIG["generate_only"]:
        return

    detailed_out = Path(CONFIG["detailed_results_out"])
    summary_out = Path(CONFIG["summary_results_out"])
    detailed_path = detailed_out if CONFIG["no_timestamp"] else add_timestamp(detailed_out, timestamp)
    summary_path = summary_out if CONFIG["no_timestamp"] else add_timestamp(summary_out, timestamp)

    results: List[dict] = []
    detailed_path.parent.mkdir(parents=True, exist_ok=True)
    with detailed_path.open("w", newline="", encoding="utf-8") as file:
        writer = None
        for instance in instances:
            print(f"\nInstance {instance['id']}")
            for algorithm_name in algorithms:
                row = run_algorithm(
                    instance=instance,
                    algorithm_name=algorithm_name,
                    time_limit_sec=CONFIG["time_limit"],
                )
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                results.append(row)
                print_result(row)

    write_csv(summarize_results(results), summary_path)
    print(f"\nDetailed results written to {detailed_path}")
    print(f"Summary results written to {summary_path}")


if __name__ == "__main__":
    main()
