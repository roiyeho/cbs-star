from __future__ import annotations

"""
Benchmark MAPF solvers on the five representative MovingAI maps used in the
main LaCAM* evaluation figure:

    random-32-32-20
    random-64-64-20
    brc202d
    warehouse-20-40-10-2-1
    maze-128-128-1

The script reads standard MovingAI .map files and random .scen files.  It does
not generate synthetic instances: for each scenario file and agent count, it
uses the first k start/goal pairs, matching the common MAPF benchmark protocol.

Expected benchmark directory
----------------------------
The directory may have any nested layout.  The script recursively searches for:

    <map-name>.map
    <map-name>-random-*.scen

For example:

    benchmarks/
      map/
        warehouse-20-40-10-2-1.map
      scen-random/
        warehouse-20-40-10-2-1-random-1.scen
        ...
        warehouse-20-40-10-2-1-random-25.scen

Default paper-style settings
----------------------------
* 25 random scenarios per map.
* random-32-32-20:             50, 100, 200, 300, 400 agents.
* Each of the other four maps: 50, 250, 500, 750, 1000 agents.
* Objective: SOC / sum-of-loss, as used by the local solver interfaces.

Example
-------
    python lacam_paper_maps_benchmark.py \
        --benchmark_dir /path/to/movingai \
        --time_limit 30

Small smoke test:
    python lacam_paper_maps_benchmark.py \
        --benchmark_dir /path/to/movingai \
        --maps random-32-32-20 \
        --agent_counts 10 20 \
        --max_scenarios 2 \
        --algorithms CompleteCBS LaCAM* ODrM* \
        --time_limit 10

The CompleteCBS entry imports the newest optimal implementation:
``complete_cbs_optimal_heuristics.py``.
"""

import argparse
import csv
import json
import math
import re
import statistics
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


Vertex = Tuple[int, int]

PAPER_MAPS = [
    "random-32-32-20",
    "random-64-64-20",
    "brc202d",
    "warehouse-20-40-10-2-1",
    "maze-128-128-1",
]

PAPER_AGENT_COUNTS: Dict[str, List[int]] = {
    "random-32-32-20": [50, 100, 200, 300, 400],
    "random-64-64-20": [50, 250, 500, 750, 1000],
    "brc202d": [50, 250, 500, 750, 1000],
    "warehouse-20-40-10-2-1": [50, 250, 500, 750, 1000],
    "maze-128-128-1": [50, 250, 500, 750, 1000],
}

ALGORITHMS = [
    "CBS",
    "CompleteCBS",
    "LaCAM",
    "LaCAM*",
    "EPEA*",
    "ODrM*",
]


# ============================================================
# VS Code run configuration
# ============================================================

USE_COMMAND_LINE_ARGS = False

VSCODE_CONFIG = {
    "benchmark_dir": Path(r"D:\git\complete-cbs\data\movingai"),
    "maps": [
        #"random-32-32-20",
        #"random-64-64-20",
        #"brc202d",
        "warehouse-10-20-10-2-1",
        #"warehouse-20-40-10-2-1",
        #"maze-32-32-4",
        #"maze-128-128-1",
    ],
    #"agent_counts": None,
    "agent_counts": [5, 10, 15, 20, 25, 30],

    # Which MovingAI scenario set to use:
    #   "auto"   -> prefer random; otherwise use even; otherwise any scenarios
    #   "random" -> require the random scenario set
    #   "even"   -> require the even scenario set
    #   "any"    -> use all matching scenarios regardless of set
    "scenario_set": "auto",

    "algorithms": [
        "CBS",
        "CompleteCBS",
        "LaCAM",
        #"LaCAM*",
        "EPEA*",
        "ODrM*",
    ],
    "max_scenarios": 25,
    "scenario_start": 1,
    "time_limit": 30.0,
    "seed": 0,
    "recompute_lower_bound": False,
    "dry_run": False,
    "instances_json": Path("lacam_paper_instances.json"),
    "detailed_csv": Path("lacam_paper_detailed.csv"),
    "summary_csv": Path("lacam_paper_summary.csv"),
    "no_timestamp": False,
}

# Union of counters used by the six local implementations.
METRIC_FIELDS = [
    "ct_expansions",
    "high_level_expansions",
    "high_level_iterations",
    "generated",
    "merges",
    "low_level_calls",
    "generator_calls",
    "low_level_expansions",
    "total_expansions",
    "low_level_time_sec",
    "root_low_level_calls",
    "root_low_level_expansions",
    "root_low_level_time_sec",
    "conflict_low_level_calls",
    "conflict_low_level_expansions",
    "conflict_low_level_time_sec",
    "merge_low_level_calls",
    "merge_low_level_expansions",
    "merge_low_level_time_sec",
    "max_meta_agent_size",
    "merge_replan_failures",
    "rewrites",
    "partial_expansions",
    "full_expansions",
    "operator_selection_calls",
    "operator_nodes_expanded",
    "complete_joint_assignments",
    "collision_prunes",
    "successors_generated",
    "duplicate_successors",
    "explored",
    "reopened",
    "max_open_size",
    "standard_expansions",
    "intermediate_expansions",
    "top_level_standard_expansions",
    "top_level_intermediate_expansions",
    "unique_standard_states_expanded",
    "generated_standard_states",
    "generated_intermediate_nodes",
    "recursive_calls",
    "policy_searches",
    "policy_cache_hits",
    "policy_cache_misses",
    "max_recursion_depth",
    "decoupled_standard_expansions",
    "subdimensional_standard_expansions",
    "full_joint_standard_expansions",
    "backprop_calls",
    "collision_group_updates",
    "backpropagated_records",
    "max_collision_group_size",
    # New Complete-CBS heuristic counters.
    "cardinal_conflicts_selected",
    "semi_cardinal_conflicts_selected",
    "non_cardinal_conflicts_selected",
    "bypasses",
    "conflict_classification_calls",
    "high_level_heuristic",
    "optimal",
    "final_cost",
]


# ============================================================
# MovingAI file parsing
# ============================================================

def natural_key(path: Path) -> Tuple[object, ...]:
    """Sort scenario suffixes numerically: ...-2.scen before ...-10.scen."""
    parts = re.split(r"(\d+)", path.name)
    return tuple(int(part) if part.isdigit() else part.lower() for part in parts)


def locate_unique_map(root: Path, map_name: str) -> Path:
    matches = sorted(root.rglob(f"{map_name}.map"))
    if not matches:
        raise FileNotFoundError(
            f"Could not find {map_name}.map recursively below {root}"
        )
    if len(matches) > 1:
        exact = [p for p in matches if p.stem == map_name]
        matches = exact or matches
    if len(matches) != 1:
        shown = "\n".join(f"  {p}" for p in matches[:10])
        raise RuntimeError(
            f"Found multiple candidates for {map_name}.map:\n{shown}"
        )
    return matches[0]


def scenario_set_of_path(path: Path, map_name: str) -> str:
    """Classify a scenario path as random, even, or other."""
    lower_name = path.name.lower()
    lower_map = map_name.lower()

    # Standard flat filenames:
    #   map-random-1.scen
    #   map-even-1.scen
    if lower_name.startswith(lower_map):
        suffix = lower_name[len(lower_map):]
        if re.search(r"(?:^|[-_.])random(?:[-_.]|$)", suffix):
            return "random"
        if re.search(r"(?:^|[-_.])even(?:[-_.]|$)", suffix):
            return "even"

    # Nested layouts such as:
    #   scen/map-name/random/...
    #   scen/map-name/even/...
    parts = [part.lower() for part in path.parts]
    try:
        map_index = max(
            index for index, part in enumerate(parts)
            if part == lower_map
        )
    except ValueError:
        map_index = -1

    trailing_parts = parts[map_index + 1:] if map_index >= 0 else parts
    if "random" in trailing_parts:
        return "random"
    if "even" in trailing_parts:
        return "even"

    return "other"


def locate_scenarios(
    root: Path,
    map_name: str,
    requested_set: str = "auto",
) -> Tuple[List[Path], str]:
    """
    Locate MovingAI scenarios for one map.

    Supports both flat layouts:
        scen/map-name-random-1.scen

    and nested layouts:
        scen/map-name/even/map-name-even-1.scen
        scen/map-name/random/1.scen
    """
    requested_set = requested_set.lower()
    valid_sets = {"auto", "random", "even", "any"}
    if requested_set not in valid_sets:
        raise ValueError(
            f"Unknown scenario_set={requested_set!r}; "
            f"expected one of {sorted(valid_sets)}"
        )

    lower_map = map_name.lower()
    candidates: Set[Path] = set()

    # 1. Recursively search inside every directory whose name is the map name.
    for directory in root.rglob("*"):
        if directory.is_dir() and directory.name.lower() == lower_map:
            candidates.update(directory.rglob("*.scen"))

    # 2. Also support flat scenario archives whose filename starts with map_name.
    for path in root.rglob("*.scen"):
        if path.name.lower().startswith(lower_map):
            candidates.add(path)

    # 3. Last-resort support for unusual paths containing the map name.
    if not candidates:
        for path in root.rglob("*.scen"):
            if any(lower_map == part.lower() for part in path.parts):
                candidates.add(path)

    classified: Dict[str, List[Path]] = {
        "random": [],
        "even": [],
        "other": [],
    }
    for path in candidates:
        classified[scenario_set_of_path(path, map_name)].append(path)

    for paths in classified.values():
        paths.sort(key=natural_key)

    if requested_set == "random":
        selected = classified["random"]
        selected_set = "random"
    elif requested_set == "even":
        selected = classified["even"]
        selected_set = "even"
    elif requested_set == "any":
        selected = sorted(candidates, key=natural_key)
        selected_set = "mixed"
    else:
        # Prefer the paper-style random set when available.  Your screenshot
        # shows that random-32-32-20 currently has only an even subfolder, so
        # auto will correctly fall back to it.
        if classified["random"]:
            selected = classified["random"]
            selected_set = "random"
        elif classified["even"]:
            selected = classified["even"]
            selected_set = "even"
        else:
            selected = classified["other"]
            selected_set = "other"

    if not selected:
        all_scenarios = sorted(root.rglob("*.scen"), key=natural_key)
        same_map = sorted(candidates, key=natural_key)

        details = [
            f"Could not find {requested_set!r} scenarios for {map_name}.",
            f"Search root: {root}",
            f"Matching scenarios of any set: {len(same_map)}",
            f"Total .scen files below root: {len(all_scenarios)}",
        ]

        if same_map:
            details.append("Matching paths found:")
            details.extend(f"  {path}" for path in same_map[:20])
            details.append(
                "Set these scenarios with scenario_set='any', or select "
                "their detected set explicitly."
            )
        else:
            details.append("Example .scen paths below the root:")
            details.extend(f"  {path}" for path in all_scenarios[:20])

        raise FileNotFoundError("\n".join(details))

    return selected, selected_set


def parse_movingai_map(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as file:
        lines = [line.rstrip("\n\r") for line in file]

    if len(lines) < 5:
        raise ValueError(f"Malformed MovingAI map: {path}")

    headers: Dict[str, str] = {}
    map_index = None

    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.lower() == "map":
            map_index = index
            break
        if " " in stripped:
            key, value = stripped.split(None, 1)
            headers[key.lower()] = value.strip()

    if map_index is None:
        raise ValueError(f"Missing 'map' header in {path}")

    try:
        height = int(headers["height"])
        width = int(headers["width"])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Missing/invalid width or height in {path}") from exc

    rows = lines[map_index + 1 : map_index + 1 + height]
    if len(rows) != height:
        raise ValueError(
            f"{path}: expected {height} map rows, found {len(rows)}"
        )
    if any(len(row) < width for row in rows):
        raise ValueError(f"{path}: at least one map row is shorter than width")

    # Standard MovingAI passable symbols are '.' and 'G'.  Treat 'S' as
    # passable too for compatibility with some custom maps.
    passable_symbols = {".", "G", "S"}
    free: Set[Vertex] = set()
    obstacles: Set[Vertex] = set()

    for y, row in enumerate(rows):
        for x, symbol in enumerate(row[:width]):
            vertex = (x, y)
            if symbol in passable_symbols:
                free.add(vertex)
            else:
                obstacles.add(vertex)

    if not free:
        raise ValueError(f"{path}: map has no traversable cells")

    return {
        "path": str(path),
        "width": width,
        "height": height,
        "free": free,
        "obstacles": obstacles,
        "num_free_cells": len(free),
        "map_type": headers.get("type", ""),
    }


def parse_scenario_file(path: Path) -> List[dict]:
    entries: List[dict] = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.lower().startswith("version"):
                continue

            fields = line.split()
            if len(fields) < 8:
                raise ValueError(
                    f"{path}:{line_number}: expected at least 8 tab/space "
                    f"separated fields, found {len(fields)}"
                )

            # MovingAI scenario format:
            # bucket map width height start_x start_y goal_x goal_y distance
            try:
                bucket = int(fields[0])
                map_token = fields[1]
                width = int(fields[2])
                height = int(fields[3])
                sx = int(fields[4])
                sy = int(fields[5])
                gx = int(fields[6])
                gy = int(fields[7])
                distance = float(fields[8]) if len(fields) >= 9 else math.nan
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid numeric scenario field"
                ) from exc

            entries.append({
                "bucket": bucket,
                "map_token": map_token,
                "width": width,
                "height": height,
                "start": (sx, sy),
                "goal": (gx, gy),
                "distance": distance,
                "line_number": line_number,
            })

    if not entries:
        raise ValueError(f"No scenario rows found in {path}")

    return entries


def validate_scenario_prefix(
    entries: Sequence[dict],
    k: int,
    map_data: dict,
    scenario_path: Path,
) -> None:
    if len(entries) < k:
        raise ValueError(
            f"{scenario_path} has only {len(entries)} agents; requested k={k}"
        )

    selected = entries[:k]
    starts = [entry["start"] for entry in selected]
    goals = [entry["goal"] for entry in selected]
    free: Set[Vertex] = map_data["free"]

    if len(set(starts)) != k:
        raise ValueError(f"{scenario_path}: duplicate starts within first {k} rows")
    if len(set(goals)) != k:
        raise ValueError(f"{scenario_path}: duplicate goals within first {k} rows")

    invalid_starts = [v for v in starts if v not in free]
    invalid_goals = [v for v in goals if v not in free]
    if invalid_starts or invalid_goals:
        raise ValueError(
            f"{scenario_path}: scenario contains blocked/out-of-map positions; "
            f"invalid_starts={invalid_starts[:3]}, invalid_goals={invalid_goals[:3]}"
        )

    for entry in selected:
        if (
            entry["width"] != map_data["width"]
            or entry["height"] != map_data["height"]
        ):
            raise ValueError(
                f"{scenario_path}:{entry['line_number']}: scenario dimensions "
                f"{entry['width']}x{entry['height']} do not match map "
                f"{map_data['width']}x{map_data['height']}"
            )


# ============================================================
# Grid utilities and instance construction
# ============================================================

def neighbors4(v: Vertex) -> Tuple[Vertex, Vertex, Vertex, Vertex]:
    x, y = v
    return ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))


def grid_graph_from_free(free: Set[Vertex]) -> Dict[Vertex, List[Vertex]]:
    return {
        vertex: [neighbor for neighbor in neighbors4(vertex) if neighbor in free]
        for vertex in free
    }


def bfs_distance(
    graph: Dict[Vertex, List[Vertex]],
    start: Vertex,
    goal: Vertex,
) -> Optional[int]:
    if start == goal:
        return 0
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        vertex, distance = queue.popleft()
        for neighbor in graph[vertex]:
            if neighbor in seen:
                continue
            if neighbor == goal:
                return distance + 1
            seen.add(neighbor)
            queue.append((neighbor, distance + 1))
    return None


def build_instance(
    map_name: str,
    map_data: dict,
    scenario_path: Path,
    scenario_index: int,
    entries: Sequence[dict],
    k: int,
    recompute_lower_bound: bool,
) -> dict:
    validate_scenario_prefix(entries, k, map_data, scenario_path)
    selected = entries[:k]

    starts = {index + 1: entry["start"] for index, entry in enumerate(selected)}
    goals = {index + 1: entry["goal"] for index, entry in enumerate(selected)}

    scenario_distances = [entry["distance"] for entry in selected]
    finite_distances = [
        distance for distance in scenario_distances if math.isfinite(distance)
    ]

    if len(finite_distances) == k and not recompute_lower_bound:
        individual_distances = [int(round(distance)) for distance in finite_distances]
    else:
        graph = grid_graph_from_free(map_data["free"])
        individual_distances = []
        for agent in range(1, k + 1):
            distance = bfs_distance(graph, starts[agent], goals[agent])
            if distance is None:
                raise ValueError(
                    f"{scenario_path}: agent {agent} cannot individually reach goal"
                )
            individual_distances.append(distance)

    lower_bound_soc = sum(individual_distances)

    return {
        "id": f"{map_name}_scen{scenario_index:02d}_k{k}",
        "map_name": map_name,
        "map_path": map_data["path"],
        "scenario_path": str(scenario_path),
        "scenario_name": scenario_path.name,
        "scenario_index": scenario_index,
        "k": k,
        "width": map_data["width"],
        "height": map_data["height"],
        "num_free_cells": map_data["num_free_cells"],
        "obstacle_density": (
            1.0
            - map_data["num_free_cells"]
            / (map_data["width"] * map_data["height"])
        ),
        "starts": starts,
        "goals": goals,
        "lower_bound_soc": lower_bound_soc,
        "mean_individual_distance": (
            lower_bound_soc / k if k else 0.0
        ),
    }


# ============================================================
# Solver dispatch and metrics
# ============================================================

def build_solver(
    algorithm_name: str,
    graph: Dict[Vertex, List[Vertex]],
    starts: Dict[int, Vertex],
    goals: Dict[int, Vertex],
    time_limit_sec: float,
    solver_seed: int,
):
    """Import solver modules lazily."""
    if algorithm_name == "CBS":
        #from cbs import CBS
        from cbs_heuristics import CBS
        return CBS(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )

    if algorithm_name == "CompleteCBS":
        # Newest complete, optimal, optimized implementation.
        from complete_cbs_optimal_heuristics_timeout import CompleteCBS
        return CompleteCBS(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec
        )

    if algorithm_name in {"LaCAM", "LaCAM*"}:
        from lacam import LaCAM
        return LaCAM(
            graph=graph,
            starts=starts,
            goals=goals,
            algorithm="lacam" if algorithm_name == "LaCAM" else "lacam_star",
            objective="SOC",
            max_runtime_sec=time_limit_sec,
            seed=solver_seed,
        )

    if algorithm_name == "EPEA*":
        from epea_star import EPEAStar
        return EPEAStar(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )

    if algorithm_name == "ODrM*":
        from odrm_star import ODrMStar
        return ODrMStar(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )

    raise ValueError(f"Unknown algorithm: {algorithm_name}")


def compute_total_expansions(
    algorithm_name: str,
    info: Dict[str, object],
) -> Optional[int]:
    if algorithm_name in {"CBS", "CompleteCBS"}:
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


def empty_metric_values() -> dict:
    return {field: None for field in METRIC_FIELDS}


def deterministic_solver_seed(
    base_seed: int,
    map_index: int,
    scenario_index: int,
    k: int,
) -> int:
    return (
        base_seed
        + 1_000_003 * map_index
        + 10_007 * scenario_index
        + 101 * k
    )


def run_algorithm(
    instance: dict,
    algorithm_name: str,
    graph: Dict[Vertex, List[Vertex]],
    time_limit_sec: float,
    solver_seed: int,
) -> dict:
    starts = instance["starts"]
    goals = instance["goals"]
    lower_bound_soc = instance["lower_bound_soc"]

    base_row = {
        "instance_id": instance["id"],
        "map_name": instance["map_name"],
        "scenario_name": instance["scenario_name"],
        "scenario_index": instance["scenario_index"],
        "k": instance["k"],
        "algorithm": algorithm_name,
        "width": instance["width"],
        "height": instance["height"],
        "num_free_cells": instance["num_free_cells"],
        "obstacle_density": instance["obstacle_density"],
        "mean_individual_distance": instance["mean_individual_distance"],
        "lower_bound_soc": lower_bound_soc,
        "time_limit_sec": time_limit_sec,
        "solver_seed": solver_seed,
    }

    started = time.perf_counter()
    try:
        solver = build_solver(
            algorithm_name=algorithm_name,
            graph=graph,
            starts=starts,
            goals=goals,
            time_limit_sec=time_limit_sec,
            solver_seed=solver_seed,
        )
        solution, info = solver.solve()
        runtime = time.perf_counter() - started

        final_cost = info.get("final_cost")
        cost_ratio_to_lb = None
        if (
            isinstance(final_cost, (int, float))
            and lower_bound_soc is not None
            and lower_bound_soc > 0
        ):
            cost_ratio_to_lb = float(final_cost) / lower_bound_soc

        metrics = {field: info.get(field) for field in METRIC_FIELDS}
        metrics["total_expansions"] = compute_total_expansions(
            algorithm_name, info
        )

        return {
            **base_row,
            "status": info.get("status"),
            "solved": solution is not None,
            "runtime_sec": runtime,
            **metrics,
            "cost_ratio_to_lb": cost_ratio_to_lb,
            "error": "",
        }

    except Exception as exc:
        runtime = time.perf_counter() - started
        return {
            **base_row,
            "status": "error",
            "solved": False,
            "runtime_sec": runtime,
            **empty_metric_values(),
            "cost_ratio_to_lb": None,
            "error": repr(exc),
        }


# ============================================================
# Saving and summary
# ============================================================

def mean_ignore_none(values: Iterable[Optional[float]]) -> Optional[float]:
    present = [float(value) for value in values if value is not None]
    return statistics.fmean(present) if present else None


def median_ignore_none(values: Iterable[Optional[float]]) -> Optional[float]:
    present = [float(value) for value in values if value is not None]
    return statistics.median(present) if present else None


def percentile_ignore_none(
    values: Iterable[Optional[float]],
    percentile: float,
) -> Optional[float]:
    present = sorted(float(value) for value in values if value is not None)
    if not present:
        return None
    if len(present) == 1:
        return present[0]
    position = (len(present) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return present[lower]
    weight = position - lower
    return present[lower] * (1 - weight) + present[upper] * weight


def status_contains(row: dict, token: str) -> bool:
    return token in str(row.get("status", "")).lower()


def summarize_results(results: Sequence[dict]) -> List[dict]:
    groups: Dict[Tuple[str, int, str], List[dict]] = {}
    for row in results:
        key = (row["map_name"], row["k"], row["algorithm"])
        groups.setdefault(key, []).append(row)

    summary: List[dict] = []
    for (map_name, k, algorithm), rows in sorted(groups.items()):
        solved = [row for row in rows if row["solved"]]
        non_error = [row for row in rows if row["status"] != "error"]

        summary.append({
            "map_name": map_name,
            "k": k,
            "algorithm": algorithm,
            "runs": len(rows),
            "solved_runs": len(solved),
            "solve_rate": len(solved) / len(rows),
            "timeout_runs": sum(status_contains(row, "timeout") for row in rows),
            "error_runs": sum(row["status"] == "error" for row in rows),
            "mean_runtime_sec_all": mean_ignore_none(
                row["runtime_sec"] for row in non_error
            ),
            "median_runtime_sec_all": median_ignore_none(
                row["runtime_sec"] for row in non_error
            ),
            "p90_runtime_sec_all": percentile_ignore_none(
                (row["runtime_sec"] for row in non_error), 0.90
            ),
            "mean_runtime_sec_solved": mean_ignore_none(
                row["runtime_sec"] for row in solved
            ),
            "median_runtime_sec_solved": median_ignore_none(
                row["runtime_sec"] for row in solved
            ),
            "mean_final_cost_solved": mean_ignore_none(
                row["final_cost"] for row in solved
            ),
            "median_final_cost_solved": median_ignore_none(
                row["final_cost"] for row in solved
            ),
            "mean_cost_ratio_to_lb_solved": mean_ignore_none(
                row["cost_ratio_to_lb"] for row in solved
            ),
            "mean_total_expansions": mean_ignore_none(
                row["total_expansions"] for row in rows
            ),
            "mean_ct_expansions": mean_ignore_none(
                row["ct_expansions"] for row in rows
            ),
            "mean_low_level_expansions": mean_ignore_none(
                row["low_level_expansions"] for row in rows
            ),
            "mean_high_level_iterations": mean_ignore_none(
                row["high_level_iterations"] for row in rows
            ),
            "mean_standard_expansions": mean_ignore_none(
                row["standard_expansions"] for row in rows
            ),
            "mean_intermediate_expansions": mean_ignore_none(
                row["intermediate_expansions"] for row in rows
            ),
            "mean_bypasses": mean_ignore_none(
                row["bypasses"] for row in rows
            ),
            "mean_max_meta_agent_size": mean_ignore_none(
                row["max_meta_agent_size"] for row in rows
            ),
            "mean_max_collision_group_size": mean_ignore_none(
                row["max_collision_group_size"] for row in rows
            ),
        })
    return summary


def write_csv(rows: Sequence[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def add_timestamp(path: Path, timestamp: str) -> Path:
    return path.with_name(f"{path.stem}_{timestamp}{path.suffix}")


def print_result(row: dict) -> None:
    runtime = row["runtime_sec"]
    runtime_text = f"{runtime:.4f}s" if runtime is not None else "NA"
    print(
        f"  {row['algorithm']:12s} | "
        f"status={str(row['status']):12s} | "
        f"solved={'yes' if row['solved'] else 'no ':3s} | "
        f"time={runtime_text:>10s} | "
        f"cost={row['final_cost']} | "
        f"total_exp={row['total_expansions']}"
    )
    if row["status"] == "error":
        print(f"    error: {row['error']}")


# ============================================================
# Main
# ============================================================

def parse_agent_counts_override(values: Optional[Sequence[int]]) -> Optional[List[int]]:
    if values is None:
        return None
    counts = sorted(set(values))
    if not counts or counts[0] <= 0:
        raise ValueError("--agent_counts values must be positive")
    return counts


def run_benchmark(config: Optional[dict] = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark MAPF solvers on the five representative MovingAI maps "
            "used in the LaCAM* evaluation."
        )
    )
    parser.add_argument(
        "--benchmark_dir",
        type=Path,
        #required=True,
        default=Path(r"D:\git\complete-cbs\data\movingai"),
        help="Root directory containing MovingAI .map and random .scen files.",
    )
    parser.add_argument(
        "--maps",
        nargs="+",
        default=PAPER_MAPS,
        choices=PAPER_MAPS,
        help="Subset of the five paper maps.",
    )
    parser.add_argument(
        "--agent_counts",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Override paper agent counts for every selected map.  When omitted, "
            "the per-map counts from the LaCAM* figure are used."
        ),
    )
    parser.add_argument(
        "--scenario_set",
        choices=["auto", "random", "even", "any"],
        default="auto",
        help=(
            "Scenario set to use. 'auto' prefers random and falls back to even."
        ),
    )
    parser.add_argument(
        "--max_scenarios",
        type=int,
        default=25,
        help="Maximum random scenario files per map (paper default: 25).",
    )
    parser.add_argument(
        "--scenario_start",
        type=int,
        default=1,
        help="One-based index of first sorted random scenario file to use.",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=ALGORITHMS,
        choices=ALGORITHMS,
    )
    parser.add_argument("--time_limit", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--recompute_lower_bound",
        action="store_true",
        help="Recompute individual shortest paths instead of trusting .scen distances.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Parse maps/scenarios and print planned runs without importing solvers.",
    )
    parser.add_argument(
        "--instances_json",
        type=Path,
        default=Path("lacam_paper_instances.json"),
    )
    parser.add_argument(
        "--detailed_csv",
        type=Path,
        default=Path("lacam_paper_detailed.csv"),
    )
    parser.add_argument(
        "--summary_csv",
        type=Path,
        default=Path("lacam_paper_summary.csv"),
    )
    parser.add_argument(
        "--no_timestamp",
        action="store_true",
        help="Write exactly the requested output names.",
    )
    if config is None:
        args = parser.parse_args()
        values = vars(args)
    else:
        values = dict(config)

    max_scenarios = int(values["max_scenarios"])
    scenario_start = int(values["scenario_start"])
    time_limit = float(values["time_limit"])

    if max_scenarios <= 0:
        raise ValueError("max_scenarios must be positive")
    if scenario_start <= 0:
        raise ValueError("scenario_start must be at least 1")
    if time_limit <= 0:
        raise ValueError("time_limit must be positive")

    benchmark_dir = Path(values["benchmark_dir"]).expanduser().resolve()
    if not benchmark_dir.is_dir():
        raise FileNotFoundError(
            f"Benchmark directory is not a directory: {benchmark_dir}"
        )

    override_counts = parse_agent_counts_override(values.get("agent_counts"))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    instances_json = (
        Path(values["instances_json"])
        if bool(values["no_timestamp"])
        else add_timestamp(Path(values["instances_json"]), timestamp)
    )
    detailed_csv = (
        Path(values["detailed_csv"])
        if bool(values["no_timestamp"])
        else add_timestamp(Path(values["detailed_csv"]), timestamp)
    )
    summary_csv = (
        Path(values["summary_csv"])
        if bool(values["no_timestamp"])
        else add_timestamp(Path(values["summary_csv"]), timestamp)
    )

    all_instances: List[dict] = []
    results: List[dict] = []

    total_maps = list(benchmark_dir.rglob("*.map"))
    total_scenarios = list(benchmark_dir.rglob("*.scen"))
    print(f"Benchmark root: {benchmark_dir}")
    print(
        f"Discovered {len(total_maps)} .map files and "
        f"{len(total_scenarios)} .scen files"
    )

    if not total_scenarios:
        raise FileNotFoundError(
            f"No .scen files were found below {benchmark_dir}. "
            "MovingAI maps and scenarios are separate downloads."
        )

    for map_index, map_name in enumerate(values["maps"]):
        map_path = locate_unique_map(benchmark_dir, map_name)
        scenario_paths, selected_scenario_set = locate_scenarios(
            benchmark_dir,
            map_name,
            requested_set=str(values.get("scenario_set", "auto")),
        )

        print(
            f"Scenario set for {map_name}: {selected_scenario_set}; "
            f"found {len(scenario_paths)} files"
        )
        for sample_path in scenario_paths[:3]:
            print(f"  {sample_path}")

        start_offset = scenario_start - 1
        scenario_paths = scenario_paths[
            start_offset : start_offset + max_scenarios
        ]
        if not scenario_paths:
            raise RuntimeError(
                f"No scenarios remain for {map_name} after --scenario_start"
            )

        map_data = parse_movingai_map(map_path)
        graph = grid_graph_from_free(map_data["free"])
        counts = override_counts or PAPER_AGENT_COUNTS[map_name]

        print(
            f"\nMap {map_name}: {map_data['width']}x{map_data['height']}, "
            f"free={map_data['num_free_cells']}, "
            f"scenarios={len(scenario_paths)}, counts={counts}"
        )

        parsed_scenarios = [
            (path, parse_scenario_file(path))
            for path in scenario_paths
        ]

        for local_scenario_index, (scenario_path, entries) in enumerate(
            parsed_scenarios,
            start=scenario_start,
        ):
            for k in counts:
                if len(entries) < k:
                    print(
                        f"Skipping {scenario_path.name}, k={k}: "
                        f"only {len(entries)} scenario rows"
                    )
                    continue

                instance = build_instance(
                    map_name=map_name,
                    map_data=map_data,
                    scenario_path=scenario_path,
                    scenario_index=local_scenario_index,
                    entries=entries,
                    k=k,
                    recompute_lower_bound=bool(values["recompute_lower_bound"]),
                )
                all_instances.append({
                    **instance,
                    # JSON-compatible representation.
                    "starts": {
                        str(agent): list(vertex)
                        for agent, vertex in instance["starts"].items()
                    },
                    "goals": {
                        str(agent): list(vertex)
                        for agent, vertex in instance["goals"].items()
                    },
                })

                print(
                    f"Instance {instance['id']}: "
                    f"LB={instance['lower_bound_soc']}, "
                    f"mean_dist={instance['mean_individual_distance']:.2f}"
                )

                if bool(values["dry_run"]):
                    continue

                for algorithm_name in values["algorithms"]:
                    solver_seed = deterministic_solver_seed(
                        int(values["seed"]),
                        map_index,
                        local_scenario_index,
                        k,
                    )
                    row = run_algorithm(
                        instance=instance,
                        algorithm_name=algorithm_name,
                        graph=graph,
                        time_limit_sec=time_limit,
                        solver_seed=solver_seed,
                    )
                    results.append(row)
                    print_result(row)

    metadata = {
        "benchmark_dir": str(benchmark_dir),
        "maps": values["maps"],
        "paper_agent_counts": PAPER_AGENT_COUNTS,
        "agent_counts_override": override_counts,
        "requested_scenario_set": values.get("scenario_set", "auto"),
        "max_scenarios": max_scenarios,
        "scenario_start": scenario_start,
        "algorithms": values["algorithms"],
        "time_limit_sec": time_limit,
        "objective": "SOC",
        "created_at": datetime.now().isoformat(),
        "instances": all_instances,
    }
    write_json(metadata, instances_json)
    print(f"\nInstances written to {instances_json}")

    if not bool(values["dry_run"]):
        write_csv(results, detailed_csv)
        write_csv(summarize_results(results), summary_csv)
        print(f"Detailed results written to {detailed_csv}")
        print(f"Summary results written to {summary_csv}")


def main() -> None:
    if USE_COMMAND_LINE_ARGS:
        run_benchmark()
    else:
        run_benchmark(VSCODE_CONFIG)


if __name__ == "__main__":
    main()
