"""Evaluate six MAPF algorithms on the ten maps used in the appendix.

Edit CONFIG and run this file in VS Code or with Python. Keep cbs.py,
cbs_star.py, and your existing mapf_algos package beside this script.
The defaults run scenarios 1–5 on all ten maps with CBS and CBS*
(400 instances, 800 solver runs). All six algorithms remain selectable.
CBS includes bypassing. CBS* is the frozen recommended version, renamed.
LaCAM* timeout incumbents are recorded separately from optimal completions.
Each fresh run writes scenario-tagged, timestamped files under
results/movingai_recommended. To resume, keep the original configuration
and set CONFIG["resume_timestamp"] to its printed timestamp. Older
untagged runs can also be resumed with their original configuration.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import inspect
import json
import math
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

SCRIPT_DIR = Path(__file__).resolve().parent

BENCHMARK_MAPS = [
    "empty-32-32",
    "random-32-32-10",
    "random-64-64-10",
    "room-32-32-4",
    "warehouse-10-20-10-2-1",
    "warehouse-10-20-10-2-2",
    "warehouse-20-40-10-2-1",
    "den520d",
    "ost003d",
    "brc202d",
]

CONFIG = {
    "benchmark_dir": SCRIPT_DIR / "data" / "movingai",
    "output_dir": SCRIPT_DIR / "results" / "movingai_recommended",
    "maps": BENCHMARK_MAPS.copy(),
    # Scenario batches: 1–5, 6–10, 11–15, 16–20, 21–25.
    # Keep all ten maps and all eight agent counts in each batch.
    "scenario_numbers": list(range(1, 6)),
    "agent_counts": list(range(5, 41, 5)),
    # Prioritize the two changed solvers; the remaining baselines are supported.
    "algorithms": ["CBS", "CBS*", "LaCAM", "LaCAM*", "EPEA*", "ODrM*"],
    "time_limit": 30.0,
    "seed": 0,
    "download_if_missing": True,
    # None starts a fresh timestamped experiment. To resume, use its timestamp.
    "resume_timestamp": None,
    "dry_run": False,
}

SOLVER_IMPORTS = {
    "CBS": ("cbs", "CBS"),
    "CBS*": ("cbs_star", "CBSStar"),
    "LaCAM": ("mapf_algos.lacam", "LaCAM"),
    "LaCAM*": ("mapf_algos.lacam", "LaCAM"),
    "EPEA*": ("mapf_algos.epea_star", "EPEAStar"),
    "ODrM*": ("mapf_algos.odrm_star", "ODrMStar"),
}
OPTIMAL_ALGORITHMS = {"CBS", "CBS*", "LaCAM*", "EPEA*", "ODrM*"}
MERGE_AND_RESTART = {"CBS*": True}
SOLVER_VARIANTS = {
    "CBS": "CBS+BP",
    "CBS*": "CBS*+BP+anchored-pair-restart+timeless-suffix-cache",
    "LaCAM": "LaCAM (first feasible solution)",
    "LaCAM*": "LaCAM* (optimal completion; timeout incumbents separate)",
    "EPEA*": "EPEA* (sum of loss)",
    "ODrM*": "ODrM* (sum of loss)",
}
OBJECTIVE = "sum_of_loss"
SCENARIO_SET = "random"
BASE_URL = "https://movingai.com/benchmarks/mapf"
MAP_ARCHIVE = "mapf-map.zip"
SCENARIO_ARCHIVE = "mapf-scen-random.zip"

METRIC_FIELDS = [
    "ct_expansions",
    "high_level_expansions",
    "generated",
    "total_expansions",
    "max_open_size",
    "low_level_calls",
    "low_level_expansions",
    "low_level_time_sec",
    "low_level_cache_hits",
    "low_level_cache_misses",
    "low_level_cache_entries",
    "root_low_level_calls",
    "root_low_level_expansions",
    "root_low_level_time_sec",
    "conflict_low_level_calls",
    "conflict_low_level_expansions",
    "conflict_low_level_time_sec",
    "conflict_detection_calls",
    "conflict_detection_time_sec",
    "bypass_attempts",
    "bypass_successes",
    "bypass_dead_end_prunes",
    "bypass_low_level_calls",
    "bypass_low_level_expansions",
    "bypass_low_level_time_sec",
    "bypass_conflict_count_calls",
    "bypass_conflict_count_time_sec",
    "bypass_merge_deferrals",
    "merge_opportunities",
    "merges",
    "restarts",
    "discarded_ct_nodes",
    "max_meta_agent_size",
    "merge_replan_successes",
    "merge_replan_failures",
    "merge_low_level_calls",
    "merge_low_level_expansions",
    "merge_low_level_time_sec",
    "loop_detection_calls",
    "loop_detection_time_sec",
    "joint_low_level_calls",
    "joint_low_level_expansions",
    "joint_low_level_cache_hits",
    "joint_low_level_cache_misses",
    "joint_low_level_time_sec",
    "uncached_joint_low_level_time_sec",
    "timeless_suffix_calls",
    "timeless_suffix_cache_hits",
    "timeless_suffix_cache_misses",
    "timeless_suffix_cache_entries",
    "timeless_suffix_expansions_saved",
    "unconstrained_recheck_calls",
    "unconstrained_recheck_successes",
    "unconstrained_recheck_infeasible",
    "unconstrained_recheck_time_sec",
    "merge_policy",
    "merge_and_restart",
    "merge_sizes",
    "merge_history",
    "final_partition",
    "high_level_iterations",
    "generator_calls",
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
    "standard_expansions",
    "intermediate_expansions",
    "recursive_calls",
    "policy_searches",
    "policy_cache_hits",
    "max_collision_group_size",
    "solutions_found",
    "initial_solution_cost",
    "incumbent_updates",
    "termination_reason",
]


# MovingAI data


def download_archive(root, name):
    archive_dir = root / "_archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    path = archive_dir / name
    if not path.exists():
        url = f"{BASE_URL}/{name}"
        partial = path.with_suffix(".zip.part")
        print(f"Downloading {url}", flush=True)
        try:
            request = Request(url, headers={"User-Agent": "CBSStar-MovingAI-Benchmark/1.0"})
            with urlopen(request, timeout=120) as response, partial.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            with ZipFile(partial) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"Corrupt archive: {url}")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)

    print(f"Extracting {path.name}", flush=True)
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupt archive: {path}; remove it and rerun")
        for member in archive.infolist():
            target = (root / member.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Unsafe archive member: {member.filename}")
        archive.extractall(root)


def index_files(root, pattern):
    files = {}
    for path in root.rglob(pattern):
        if path.is_file():
            files.setdefault(path.name, []).append(path)
    return files


def unique_file(index, name):
    paths = index.get(name, [])
    if not paths:
        raise FileNotFoundError(f"Missing benchmark file: {name}")
    if len(paths) != 1:
        raise ValueError(f"Multiple files named {name}: {paths}")
    return paths[0]


def scenario_filename(map_name, scenario_number):
    return f"{map_name}-{SCENARIO_SET}-{scenario_number}.scen"


def locate_benchmark_files(config):
    root = Path(config["benchmark_dir"]).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    map_names = [f"{name}.map" for name in config["maps"]]
    scenario_names = [
        scenario_filename(name, number)
        for name in config["maps"]
        for number in config["scenario_numbers"]
    ]
    maps = index_files(root, "*.map")
    scenarios = index_files(root, "*.scen")
    if config["download_if_missing"]:
        if any(name not in maps for name in map_names):
            download_archive(root, MAP_ARCHIVE)
            maps = index_files(root, "*.map")
        if any(name not in scenarios for name in scenario_names):
            download_archive(root, SCENARIO_ARCHIVE)
            scenarios = index_files(root, "*.scen")
    return (
        {name: unique_file(maps, f"{name}.map") for name in config["maps"]},
        {name: unique_file(scenarios, name) for name in scenario_names},
    )


def read_map(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    headers = {}
    for i, line in enumerate(lines):
        if line.strip().lower() == "map":
            rows = lines[i + 1:]
            break
        key, value = line.split(None, 1)
        headers[key.lower()] = value
    else:
        raise ValueError(f"Missing map header: {path}")
    width, height = int(headers["width"]), int(headers["height"])
    rows = rows[:height]
    if len(rows) != height or any(len(row) < width for row in rows):
        raise ValueError(f"Invalid map dimensions: {path}")
    # Preserve the passable symbols and coordinate convention of the old driver.
    free = {(x, y) for y, row in enumerate(rows)
            for x, symbol in enumerate(row[:width]) if symbol in {".", "G", "S"}}
    if not free:
        raise ValueError(f"Map has no traversable cells: {path}")
    return width, height, free


def grid_graph(free):
    # Preserve the old driver's four-neighbor successor order for tie-breaking.
    return {
        (x, y): [v for v in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
                 if v in free]
        for x, y in free
    }


def read_scenario(path, map_name, width, height):
    entries = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.lower().startswith("version"):
            continue
        fields = line.split()
        if len(fields) < 9:
            raise ValueError(f"Invalid scenario row in {path}: {line}")
        _, name, w, h, sx, sy, gx, gy, distance = fields[:9]
        if Path(name).stem.lower() != map_name.lower() or (int(w), int(h)) != (width, height):
            raise ValueError(f"Scenario does not match map: {path}")
        entries.append(((int(sx), int(sy)), (int(gx), int(gy)), float(distance)))
    return entries


def build_instances(config, maps, scenarios):
    instances = []
    for map_name in config["maps"]:
        map_path = maps[map_name]
        width, height, free = read_map(map_path)
        for number in config["scenario_numbers"]:
            name = scenario_filename(map_name, number)
            path = scenarios[name]
            entries = read_scenario(path, map_name, width, height)
            for k in config["agent_counts"]:
                if len(entries) < k:
                    raise ValueError(f"{path} has only {len(entries)} pairs; requested {k}")
                selected = entries[:k]
                starts = {i: start for i, (start, _, _) in enumerate(selected, 1)}
                goals = {i: goal for i, (_, goal, _) in enumerate(selected, 1)}
                if len(set(starts.values())) != k or len(set(goals.values())) != k:
                    raise ValueError(f"Duplicate starts or goals: {path}, k={k}")
                if not set(starts.values()) <= free or not set(goals.values()) <= free:
                    raise ValueError(f"Blocked start or goal: {path}, k={k}")
                distances = [distance for _, _, distance in selected]
                distance_sum = sum(distances) if all(map(math.isfinite, distances)) else None
                instances.append({
                    "id": f"{map_name}_scen{number:02d}_k{k}",
                    "map_name": map_name,
                    "map_path": str(map_path),
                    "scenario_name": name,
                    "scenario_path": str(path),
                    "scenario_index": number,
                    "k": k,
                    "width": width,
                    "height": height,
                    "num_free_cells": len(free),
                    "obstacle_density": 1 - len(free) / (width * height),
                    "scenario_distance_sum": distance_sum,
                    "mean_individual_distance": distance_sum / k if distance_sum is not None else None,
                    "starts": starts,
                    "goals": goals,
                })
    return instances


# Solver loading and independent validation.


def load_solvers(algorithms):
    """Check every requested implementation before downloading benchmark data."""
    solvers = {}
    failures = []
    for algorithm in algorithms:
        module_name, class_name = SOLVER_IMPORTS[algorithm]
        try:
            module = importlib.import_module(module_name)
            solver_class = getattr(module, class_name)
            if not callable(solver_class):
                raise TypeError(f"{class_name} is not callable")
            solvers[algorithm] = solver_class
        except (ImportError, AttributeError, TypeError) as exc:
            failures.append(f"{algorithm}: {module_name}.{class_name}: {exc}")
    if failures:
        raise ImportError(
            "Required solver implementations are unavailable. Keep cbs.py, "
            "cbs_star.py, and your existing mapf_algos package beside this "
            "script. No algorithms were skipped.\n" + "\n".join(failures)
        )
    return solvers


def solver_sources(solvers):
    """Fingerprint the selected implementations and imported package helpers."""
    module_names = {solver.__module__ for solver in solvers.values()}
    if any(name.startswith("mapf_algos.") for name in module_names):
        module_names.update(
            name for name in sys.modules
            if name == "mapf_algos" or name.startswith("mapf_algos.")
        )
    sources = {}
    for name in sorted(module_names):
        module = sys.modules.get(name)
        try:
            filename = inspect.getsourcefile(module) if module is not None else None
        except TypeError:
            filename = None  # A namespace package has no __init__.py source.
        if filename is not None:
            path = Path(filename).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Cannot fingerprint solver source: {path}")
            sources[name] = path
    for algorithm, solver in solvers.items():
        if solver.__module__ not in sources:
            raise ValueError(f"Cannot identify the Python source for {algorithm}")
    return sources


def instance_seed(base_seed, instance_id):
    """Stable 32-bit seed shared by randomized algorithms on one instance."""
    payload = f"{base_seed}:{instance_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def individual_paths(algorithm, solution):
    if algorithm == "CBS":
        return {agent: list(path) for agent, path in solution.items()}
    paths = {}
    for group, joint_path in solution.items():
        if any(len(configuration) != len(group) for configuration in joint_path):
            raise ValueError("Joint path dimensions do not match the meta-agent")
        for i, agent in enumerate(sorted(group)):
            if agent in paths:
                raise ValueError(f"Agent {agent} appears in multiple meta-agents")
            paths[agent] = [configuration[i] for configuration in joint_path]
    return paths


def validate_solution(instance, graph, algorithm, solution):
    """Check endpoints, legal moves, vertex/swap conflicts, and sum-of-loss."""
    paths = individual_paths(algorithm, solution)
    starts, goals = instance["starts"], instance["goals"]
    if set(paths) != set(starts):
        raise ValueError("Returned solution does not cover exactly the given agents")
    cost = 0
    for agent, path in paths.items():
        if not path or path[0] != starts[agent] or path[-1] != goals[agent]:
            raise ValueError(f"Invalid endpoints for agent {agent}")
        for u, v in zip(path, path[1:]):
            if u != v and v not in graph[u]:
                raise ValueError(f"Illegal move by agent {agent}: {u} -> {v}")
            cost += int(not (u == v == goals[agent]))

    def loc(path, t):
        return path[min(t, len(path) - 1)]

    for t in range(max(map(len, paths.values()))):
        occupied, moves = set(), set()
        for path in paths.values():
            u, v = loc(path, t), loc(path, t + 1)
            if u in occupied:
                raise ValueError(f"Vertex conflict at t={t}, vertex={u}")
            occupied.add(u)
            if u != v:
                if (v, u) in moves:
                    raise ValueError(f"Edge-swap conflict at t={t}: {u}, {v}")
                moves.add((u, v))
    return cost


def run_algorithm(instance, algorithm, graph, time_limit, solver_seed=0, solvers=None):
    """Run one solver; preserve feasible timeout incumbents without completing it.

    ``solved`` means a timely solution meeting the algorithm's criterion:
    feasibility for LaCAM and certified optimality for the other algorithms.
    ``completed`` additionally includes a timely infeasibility certificate.
    ``solution_found`` means a valid returned path exists, possibly an incumbent
    or a late return. It does not by itself certify a result within the cutoff.
    """
    if solvers is None:
        solvers = load_solvers([algorithm])
    base = {key: instance[key] for key in (
        "map_name", "scenario_name", "scenario_index", "k", "width", "height",
        "num_free_cells", "obstacle_density", "mean_individual_distance",
        "scenario_distance_sum",
    )}
    info, solution, error = {}, None, ""
    initialization_sec = None
    started = time.perf_counter()
    try:
        options = {}
        if algorithm in MERGE_AND_RESTART:
            options["merge_and_restart"] = MERGE_AND_RESTART[algorithm]
        if algorithm in {"LaCAM", "LaCAM*"}:
            options["algorithm"] = "lacam" if algorithm == "LaCAM" else "lacam_star"
            options["seed"] = solver_seed
        solver = solvers[algorithm](
            graph=graph, starts=instance["starts"], goals=instance["goals"],
            objective=OBJECTIVE, max_runtime_sec=time_limit, **options,
        )
        # Include initialization in the common wall-clock budget.
        initialization_sec = time.perf_counter() - started
        remaining = time_limit - initialization_sec
        if remaining > 0:
            solver.max_runtime_sec = remaining
            solution, info = solver.solve()
        else:
            info = {"status": "timeout"}
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    runtime = time.perf_counter() - started
    solver_status = str(info.get("status", "error"))
    status = solver_status
    verified_cost = None
    timeout_statuses = {"timeout", "solution_t", "solution_timeout", "timeout_with_incumbent"}
    timed_out = (
        runtime >= time_limit
        or info.get("timed_out") is True
        or solver_status in timeout_statuses
    )
    if not error:
        try:
            if solution is not None:
                verified_cost = validate_solution(instance, graph, algorithm, solution)
                if info.get("final_cost") != verified_cost:
                    raise ValueError(f"Reported cost {info.get('final_cost')} != verified cost {verified_cost}")
            if solver_status in {"solution", "solution_t", "solution_timeout"} and solution is None:
                raise ValueError("Solver reported a solution but returned none")
            if solver_status in {"error", "internal_error"}:
                raise ValueError(f"Solver returned {solver_status}: {info.get('error_message', '')}")
            if solver_status not in timeout_statuses | {"solution", "no_solution", "no_solution_at_root"}:
                raise ValueError(f"Unexpected solver status: {solver_status}")
            if solution is not None and solver_status in {"no_solution", "no_solution_at_root"}:
                raise ValueError("Solver returned a path with an infeasibility status")
            if timed_out:
                status = "timeout"
            elif solution is not None and algorithm in OPTIMAL_ALGORITHMS and info.get("optimal") is not True:
                raise ValueError(f"{algorithm} returned a solution without certifying optimality")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    if error:
        status = "error"
        verified_cost = None
    solution_found = verified_cost is not None
    solved = status == "solution" and solution_found
    completed = solved or status in {"no_solution", "no_solution_at_root"}
    optimal = solved and algorithm in OPTIMAL_ALGORITHMS and info.get("optimal") is True
    incumbent_cost = verified_cost if solution_found and not solved else None
    metrics = {field: info.get(field) for field in METRIC_FIELDS}
    for field in ("merge_sizes", "merge_history", "final_partition"):
        if metrics[field] is not None:
            metrics[field] = json.dumps(metrics[field], separators=(",", ":"))
    return {
        "instance_id": instance["id"], **base, "algorithm": algorithm,
        "solver_variant": SOLVER_VARIANTS[algorithm],
        "objective": OBJECTIVE, "time_limit_sec": time_limit, "solver_seed": solver_seed,
        "status": status, "solver_status": solver_status,
        "solved": solved, "completed": completed, "solution_found": solution_found,
        "optimal": optimal, "infeasibility_proved": completed and not solved,
        "runtime_sec": runtime, "initialization_sec": initialization_sec,
        "capped_runtime_sec": runtime if completed else time_limit,
        "final_cost": verified_cost if solved else None,
        "returned_solution_cost": verified_cost,
        "incumbent_cost": incumbent_cost,
        "incumbent_time_sec": info.get("incumbent_time_sec") if incumbent_cost is not None else None,
        "first_solution_time_sec": info.get("first_solution_time_sec"),
        **metrics,
        "bypasses": info.get("bypass_successes"),  # Compatible with old summaries.
        "error": error,
    }


# Reproducible output, incremental checkpointing, and summaries.


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as out:
        json.dump(data, out, indent=2, allow_nan=False)
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def as_bool(value):
    return str(value).lower() == "true"


def mean_field(rows, field):
    values = [float(row[field]) for row in rows if row.get(field) not in (None, "")]
    return statistics.fmean(values) if values else None


def summarize_group(rows):
    solved = [row for row in rows if as_bool(row["solved"])]
    completed = [row for row in rows if as_bool(row["completed"])]
    found = [row for row in rows if as_bool(row["solution_found"])]
    incumbents = [row for row in rows if row.get("incumbent_cost") not in (None, "")]
    non_error = [row for row in rows if row["status"] != "error"]
    return {
        "runs": len(rows),
        "solved_runs": len(solved),
        "solve_rate": len(solved) / len(rows),
        "completed_runs": len(completed),
        "completion_rate": len(completed) / len(rows),
        "solution_found_runs": len(found),
        "solution_found_rate": len(found) / len(rows),
        "optimal_solution_runs": sum(as_bool(row["optimal"]) for row in rows),
        "infeasibility_proved_runs": sum(as_bool(row["infeasibility_proved"]) for row in rows),
        "timeout_incumbent_runs": len(incumbents),
        "timeout_runs": sum(row["status"] == "timeout" for row in rows),
        "error_runs": sum(row["status"] == "error" for row in rows),
        "mean_capped_runtime_sec": mean_field(rows, "capped_runtime_sec"),
        "mean_runtime_sec_all": mean_field(non_error, "runtime_sec"),
        "mean_runtime_sec_solved": mean_field(solved, "runtime_sec"),
        "mean_final_cost_solved": mean_field(solved, "final_cost"),
        "mean_incumbent_cost": mean_field(incumbents, "incumbent_cost"),
        "mean_returned_solution_cost": mean_field(found, "returned_solution_cost"),
        "runs_with_merges": sum(int(row.get("merges") or 0) > 0 for row in rows),
        "runs_with_bypasses": sum(int(row.get("bypass_successes") or 0) > 0 for row in rows),
        **{f"mean_{field}": mean_field(rows, field) for field in (
            "ct_expansions", "low_level_expansions", "total_expansions",
            "merges", "restarts", "discarded_ct_nodes", "max_meta_agent_size",
            "bypasses", "bypass_attempts", "bypass_successes", "bypass_merge_deferrals",
            "merge_opportunities", "joint_low_level_time_sec",
            "timeless_suffix_calls", "timeless_suffix_cache_hits",
            "timeless_suffix_cache_misses", "timeless_suffix_cache_entries",
            "timeless_suffix_expansions_saved", "unconstrained_recheck_calls",
            "unconstrained_recheck_successes", "unconstrained_recheck_infeasible",
            "unconstrained_recheck_time_sec",
            "bypass_conflict_count_time_sec", "loop_detection_time_sec",
            "high_level_iterations", "generator_calls", "partial_expansions",
            "operator_nodes_expanded", "standard_expansions", "intermediate_expansions",
            "recursive_calls", "max_collision_group_size", "incumbent_updates",
        )},
    }


def scenario_tag(numbers):
    """Encode the exact selected scenario set using compact inclusive ranges.

    Examples: [1, 2, 3, 4, 5] -> scen01-05; [1, 3, 4] -> scen01_03-04.
    """
    ordered = sorted(numbers)
    ranges = []
    start = end = ordered[0]
    for number in ordered[1:]:
        if number == end + 1:
            end = number
        else:
            ranges.append(f"{start:02d}" if start == end else f"{start:02d}-{end:02d}")
            start = end = number
    ranges.append(f"{start:02d}" if start == end else f"{start:02d}-{end:02d}")
    return "scen" + "_".join(ranges)


def output_path(output_dir, stem, extension, file_tag):
    suffix = f"_{file_tag}" if file_tag != "legacy" else ""
    return output_dir / f"{stem}{suffix}.{extension}"


def save_summaries(rows, output_dir, file_tag):
    groups, by_algorithm = {}, {}
    for row in rows:
        key = row["map_name"], int(row["k"]), row["algorithm"]
        groups.setdefault(key, []).append(row)
        by_algorithm.setdefault(row["algorithm"], []).append(row)
    write_csv(output_path(output_dir, "movingai_summary", "csv", file_tag), [
        {"map_name": name, "k": k, "algorithm": algorithm, **summarize_group(group)}
        for (name, k, algorithm), group in sorted(groups.items())
    ])
    write_csv(output_path(output_dir, "movingai_aggregate", "csv", file_tag), [
        {"algorithm": algorithm, **summarize_group(group)}
        for algorithm, group in sorted(by_algorithm.items())
    ])


def load_results(path, expected_keys):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    seen = set()
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Incomplete CSV row in {path}; inspect it before resuming")
        key = row["instance_id"], row["algorithm"]
        if key not in expected_keys or key in seen:
            raise ValueError(f"Unexpected or duplicate result key: {key}")
        seen.add(key)
    # Retry failed executions on resume, but retain solutions and timeouts.
    valid = [row for row in rows if row["status"] != "error"]
    if len(valid) != len(rows):
        if valid:
            write_csv(path, valid)
        else:
            path.unlink()
    return valid


def validate_config(config):
    for field in ("maps", "scenario_numbers", "agent_counts", "algorithms"):
        values = config[field]
        if not values or len(set(values)) != len(values):
            raise ValueError(f"CONFIG[{field!r}] must be nonempty with no duplicates")
    if set(config["algorithms"]) - SOLVER_IMPORTS.keys():
        raise ValueError(f"Supported algorithms: {', '.join(SOLVER_IMPORTS)}")
    if any(type(n) is not int or n <= 0 for n in config["scenario_numbers"] + config["agent_counts"]):
        raise ValueError("Scenario numbers and agent counts must be positive integers")
    if not math.isfinite(config["time_limit"]) or config["time_limit"] <= 0:
        raise ValueError("time_limit must be positive and finite")
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")


def run_benchmark(config):
    validate_config(config)
    # Import and fingerprint all selected implementations before any dataset work.
    solvers = load_solvers(config["algorithms"])
    sources = solver_sources(solvers)
    maps, scenarios = locate_benchmark_files(config)
    instances = build_instances(config, maps, scenarios)
    for instance in instances:
        instance["solver_seed"] = instance_seed(config["seed"], instance["id"])
    algorithms = config["algorithms"]
    time_limit = float(config["time_limit"])
    total_runs = len(instances) * len(algorithms)
    print(f"{len(maps)} maps | {len(instances)} instances | {total_runs} solver runs", flush=True)

    output_dir = Path(config["output_dir"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = config.get("resume_timestamp")
    resuming = timestamp is not None
    if resuming:
        if timestamp != "legacy" and (not isinstance(timestamp, str) or not re.fullmatch(r"\d{8}_\d{6}(?:_\d{6})?", timestamp)):
            raise ValueError("resume_timestamp must be YYYYMMDD_HHMMSS (or the exact printed timestamp), None, or 'legacy'")
    else:
        now = datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        # Avoid overwriting an experiment launched in the same second.
        if any(output_dir.glob(f"movingai_*_{timestamp}.*")):
            timestamp = now.strftime("%Y%m%d_%H%M%S_%f")
        if any(output_dir.glob(f"movingai_*_{timestamp}.*")):
            raise FileExistsError(f"Experiment timestamp already exists: {timestamp}")
    batch_tag = scenario_tag(config["scenario_numbers"])
    file_tag = f"{batch_tag}_{timestamp}" if timestamp != "legacy" else "legacy"
    # Preserve compatibility with runs started before scenario tags were added.
    # Resume in their original files, never rename or silently mix runs.
    if resuming and not output_path(output_dir, "movingai_instances", "json", file_tag).exists():
        old_metadata = output_path(output_dir, "movingai_instances", "json", timestamp)
        if old_metadata.exists():
            file_tag = timestamp
    metadata_path = output_path(output_dir, "movingai_instances", "json", file_tag)
    results_path = output_path(output_dir, "movingai_detailed", "csv", file_tag)
    print(f"Scenario batch: {batch_tag} | Run timestamp: {timestamp}", flush=True)
    print(f"Results directory: {output_dir}", flush=True)
    print(f"Detailed results: {results_path.name}", flush=True)
    if resuming and not metadata_path.exists():
        raise FileNotFoundError(
            f"No experiment metadata for {batch_tag} and resume_timestamp={timestamp!r}: {metadata_path}"
        )
    protocol = {
        "maps": config["maps"], "scenario_set": SCENARIO_SET,
        "scenario_numbers": config["scenario_numbers"],
        "agent_counts": config["agent_counts"], "algorithms": algorithms,
        "time_limit_sec": time_limit, "objective": OBJECTIVE,
        "seed": config["seed"],
        "seed_derivation": "first 4 SHA-256 bytes of UTF-8 f'{base_seed}:{instance_id}', big endian",
        "instance_definition": "first k rows of each official random scenario",
        "timing": "initialization and solve; validation excluded; cooperative deadline",
        "map_sha256": {name: sha256(path) for name, path in maps.items()},
        "scenario_sha256": {name: sha256(path) for name, path in scenarios.items()},
        "benchmark_protocol_version": 4,
        "completion_definition": "timely feasible solution for LaCAM; timely optimal solution for all other solvers; or proven infeasibility",
        "solution_found_definition": "valid returned path, including timeout incumbents and late returns; does not alone certify a result within cutoff",
        "solver_variants": {name: SOLVER_VARIANTS[name] for name in algorithms},
        "merge_and_restart_by_algorithm": {
            name: MERGE_AND_RESTART.get(name) for name in algorithms
        },
        "source_sha256": {name: sha256(path) for name, path in sources.items()},
    }
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not resuming:
            raise FileExistsError(f"Experiment already exists: {metadata_path}")
        if existing.get("protocol") != protocol:
            raise ValueError("Existing benchmark uses a different configuration, data, or source code. "
                             "Set resume_timestamp=None to start a new experiment in the same directory.")
    elif results_path.exists():
        raise ValueError("Results exist without matching protocol metadata; choose a new run timestamp")
    else:
        atomic_json(metadata_path, {**protocol, "protocol": protocol,
                                    "driver_sha256": sha256(__file__), "run_timestamp": timestamp,
                                    "scenario_batch": batch_tag,
                                    "source_paths": {name: str(path) for name, path in sources.items()},
                                    "python_version": sys.version,
                                    "instances": instances})

    if config["dry_run"]:
        print(f"Validated all instances; metadata: {metadata_path}")
        return
    expected = {(instance["id"], algorithm) for instance in instances for algorithm in algorithms}
    rows = load_results(results_path, expected) if resuming else []
    completed = {(row["instance_id"], row["algorithm"]) for row in rows}
    costs = {}
    for row in rows:
        if as_bool(row["optimal"]):
            value = int(row["final_cost"])
            previous = costs.setdefault(row["instance_id"], value)
            if previous != value:
                raise ValueError(f"Previously recorded optimal costs disagree: {row['instance_id']}")
    print(f"{'Resuming' if resuming else 'Starting'} with {len(completed)}/{total_runs} recorded runs", flush=True)

    try:
        with results_path.open("a", newline="", encoding="utf-8") as out:
            writer = None
            graph, current_map = None, None
            for instance in instances:
                pending = [a for a in algorithms if (instance["id"], a) not in completed]
                if not pending:
                    continue
                if current_map != instance["map_name"]:
                    if current_map is not None:
                        save_summaries(rows, output_dir, file_tag)
                    current_map = instance["map_name"]
                    _, _, free = read_map(maps[current_map])
                    graph = grid_graph(free)
                    del free
                    print(f"\nMap: {current_map}", flush=True)
                for algorithm in pending:
                    row = run_algorithm(
                        instance, algorithm, graph, time_limit,
                        solver_seed=instance["solver_seed"], solvers=solvers,
                    )
                    if row["optimal"]:
                        previous = costs.setdefault(instance["id"], row["final_cost"])
                        if previous != row["final_cost"]:
                            row.update(status="error", solved=False, completed=False, optimal=False,
                                       capped_runtime_sec=time_limit,
                                       error=f"Optimal costs disagree: {previous} vs {row['final_cost']}")
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=list(row))
                        if out.tell() == 0:
                            writer.writeheader()
                    writer.writerow(row)
                    out.flush()
                    rows.append(row)
                    print_result(row, len(rows), total_runs)
                    if row["status"] == "error":
                        raise RuntimeError(f"{instance['id']} / {algorithm}: {row['error']}")
    finally:
        save_summaries(rows, output_dir, file_tag)
        print(f"Saved {len(rows)}/{total_runs} runs to {results_path}", flush=True)


def print_result(row, index, total):
    """Show only applicable search counters and label timeout incumbents."""
    algorithm = row["algorithm"]
    def counter(field):
        value = row.get(field)
        return "-" if value is None else value

    extras = ""
    if algorithm in {"CBS", "CBS*"}:
        extras = (
            f" | BP={counter('bypass_successes')} | merges={counter('merges')}"
            f" | max_group={counter('max_meta_agent_size')}"
            f" | suffix_hits={counter('timeless_suffix_cache_hits')}"
        )
    if row["incumbent_cost"] is not None:
        extras += f" | incumbent={row['incumbent_cost']} (not certified optimal)"
    print(
        f"[{index}/{total}] {row['instance_id']} | {algorithm:6s} | "
        f"{row['status']:12s} | {row['runtime_sec']:8.3f}s | "
        f"cost={row['final_cost']} | optimal={row['optimal']}{extras}",
        flush=True,
    )


if __name__ == "__main__":
    run_benchmark(CONFIG)
