"""MovingAI evaluation of the recommended CBS* version.

Edit CONFIG and run this file in VS Code or with Python. Keep cbs.py and
cbs_star_recommended.py in the same directory as this script. The default
runs only the recommended solver, so existing CBS results can be reused.
Add "CBS" to CONFIG["algorithms"] for a fresh paired baseline comparison.
Only the Python standard library is required by this benchmark driver.
Each fresh run writes timestamped files under results/movingai_recommended.
To resume this version, set CONFIG["resume_timestamp"] to its printed timestamp.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from cbs import CBS
from cbs_star_recommended import CBSStar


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
    "maps": ["room-32-32-4"],  # Use BENCHMARK_MAPS.copy() for the full benchmark.
    "scenario_numbers": list(range(1, 26)),
    "agent_counts": list(range(5, 41, 5)),
    # One candidate only: 200 runs on this map. Add "CBS" for a paired comparison.
    "algorithms": ["CBS", "CBS* (Recommended)"],
    "time_limit": 30.0,
    "download_if_missing": True,
    # None starts a fresh timestamped experiment. To resume, use its timestamp.
    "resume_timestamp": None,
    "dry_run": False,
}

SOLVERS = {"CBS": CBS, "CBS* (Recommended)": CBSStar}
MERGE_AND_RESTART = {"CBS* (Recommended)": True}
SOLVER_VARIANTS = {
    "CBS": "CBS+BP",
    "CBS* (Recommended)": "CBS*+BP+anchored-pair-restart+timeless-suffix-cache",
}
OBJECTIVE = "sum_of_loss"
SCENARIO_SET = "random"
BASE_URL = "https://movingai.com/benchmarks/mapf"
MAP_ARCHIVE = "mapf-map.zip"
SCENARIO_ARCHIVE = "mapf-scen-random.zip"

METRIC_FIELDS = [
    "optimal",
    "final_cost",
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


# Run and independently validate the two solvers.


def individual_paths(algorithm, solution):
    if algorithm == "CBS":
        return {agent: list(path) for agent, path in solution.items()}
    paths = {}
    for group, joint_path in solution.items():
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


def run_algorithm(instance, algorithm, graph, time_limit):
    base = {key: instance[key] for key in (
        "map_name", "scenario_name", "scenario_index", "k", "width", "height",
        "num_free_cells", "obstacle_density", "mean_individual_distance",
        "scenario_distance_sum",
    )}
    info, solution, error = {}, None, ""
    started = time.perf_counter()
    try:
        options = {}
        if algorithm in MERGE_AND_RESTART:
            options["merge_and_restart"] = MERGE_AND_RESTART[algorithm]
        solver = SOLVERS[algorithm](
            graph=graph, starts=instance["starts"], goals=instance["goals"],
            objective=OBJECTIVE, max_runtime_sec=time_limit, **options,
        )
        # Include initialization in the common wall-clock budget.
        remaining = time_limit - (time.perf_counter() - started)
        if remaining > 0:
            solver.max_runtime_sec = remaining
            solution, info = solver.solve()
        else:
            info = {"status": "timeout"}
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    runtime = time.perf_counter() - started
    status = str(info.get("status", "error"))
    if not error:
        try:
            if solution is not None:
                verified_cost = validate_solution(instance, graph, algorithm, solution)
                if info.get("final_cost") != verified_cost:
                    raise ValueError(f"Reported cost {info.get('final_cost')} != verified cost {verified_cost}")
            if status == "solution" and solution is None:
                raise ValueError("Solver reported a solution but returned none")
            if status == "error":
                raise ValueError("Solver returned error status")
            if runtime >= time_limit or status == "timeout":
                status = "timeout"
            elif solution is not None and (status != "solution" or info.get("optimal") is not True):
                raise ValueError(f"Unexpected status for optimal solver: {status}")
            elif status not in {"solution", "no_solution", "no_solution_at_root"}:
                raise ValueError(f"Unexpected solver status: {status}")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    if error:
        status = "error"
    solved = status == "solution" and solution is not None
    metrics = {field: info.get(field) for field in METRIC_FIELDS}
    if not solved:
        metrics["final_cost"] = None
    if status in {"timeout", "error"}:
        metrics["optimal"] = False
    for field in ("merge_sizes", "merge_history", "final_partition"):
        if metrics[field] is not None:
            metrics[field] = json.dumps(metrics[field], separators=(",", ":"))
    return {
        "instance_id": instance["id"], **base, "algorithm": algorithm,
        "solver_variant": SOLVER_VARIANTS[algorithm],
        "objective": OBJECTIVE, "time_limit_sec": time_limit,
        "status": status, "solved": solved, "runtime_sec": runtime,
        "capped_runtime_sec": runtime if solved else time_limit,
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
    non_error = [row for row in rows if row["status"] != "error"]
    return {
        "runs": len(rows),
        "solved_runs": len(solved),
        "solve_rate": len(solved) / len(rows),
        "timeout_runs": sum(row["status"] == "timeout" for row in rows),
        "error_runs": sum(row["status"] == "error" for row in rows),
        "mean_capped_runtime_sec": mean_field(rows, "capped_runtime_sec"),
        "mean_runtime_sec_all": mean_field(non_error, "runtime_sec"),
        "mean_runtime_sec_solved": mean_field(solved, "runtime_sec"),
        "mean_final_cost_solved": mean_field(solved, "final_cost"),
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
        )},
    }


def output_path(output_dir, stem, extension, timestamp):
    suffix = f"_{timestamp}" if timestamp != "legacy" else ""
    return output_dir / f"{stem}{suffix}.{extension}"


def save_summaries(rows, output_dir, timestamp):
    groups, by_algorithm = {}, {}
    for row in rows:
        key = row["map_name"], int(row["k"]), row["algorithm"]
        groups.setdefault(key, []).append(row)
        by_algorithm.setdefault(row["algorithm"], []).append(row)
    write_csv(output_path(output_dir, "movingai_summary", "csv", timestamp), [
        {"map_name": name, "k": k, "algorithm": algorithm, **summarize_group(group)}
        for (name, k, algorithm), group in sorted(groups.items())
    ])
    write_csv(output_path(output_dir, "movingai_aggregate", "csv", timestamp), [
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
    if set(config["algorithms"]) - SOLVERS.keys():
        raise ValueError(f"Supported algorithms: {', '.join(SOLVERS)}")
    if any(type(n) is not int or n <= 0 for n in config["scenario_numbers"] + config["agent_counts"]):
        raise ValueError("Scenario numbers and agent counts must be positive integers")
    if not math.isfinite(config["time_limit"]) or config["time_limit"] <= 0:
        raise ValueError("time_limit must be positive and finite")


def run_benchmark(config):
    validate_config(config)
    maps, scenarios = locate_benchmark_files(config)
    instances = build_instances(config, maps, scenarios)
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
    metadata_path = output_path(output_dir, "movingai_instances", "json", timestamp)
    results_path = output_path(output_dir, "movingai_detailed", "csv", timestamp)
    print(f"Run timestamp: {timestamp} | Results directory: {output_dir}", flush=True)
    if resuming and not metadata_path.exists():
        raise FileNotFoundError(f"No experiment metadata for resume_timestamp={timestamp!r}: {metadata_path}")
    protocol = {
        "maps": config["maps"], "scenario_set": SCENARIO_SET,
        "scenario_numbers": config["scenario_numbers"],
        "agent_counts": config["agent_counts"], "algorithms": algorithms,
        "time_limit_sec": time_limit, "objective": OBJECTIVE,
        "instance_definition": "first k rows of each official random scenario",
        "timing": "initialization and solve; validation excluded; cooperative deadline",
        "map_sha256": {name: sha256(path) for name, path in maps.items()},
        "scenario_sha256": {name: sha256(path) for name, path in scenarios.items()},
        "benchmark_protocol_version": 3,
        "solver_variants": {name: SOLVER_VARIANTS[name] for name in algorithms},
        "merge_and_restart_by_algorithm": {
            name: MERGE_AND_RESTART.get(name) for name in algorithms
        },
        "source_sha256": {name: sha256(SCRIPT_DIR / name) for name in (
            "cbs.py", "cbs_star_recommended.py")},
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
                                    "instances": instances})

    if config["dry_run"]:
        print(f"Validated all instances; metadata: {metadata_path}")
        return
    expected = {(instance["id"], algorithm) for instance in instances for algorithm in algorithms}
    rows = load_results(results_path, expected) if resuming else []
    completed = {(row["instance_id"], row["algorithm"]) for row in rows}
    costs = {}
    for row in rows:
        if as_bool(row["solved"]):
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
                        save_summaries(rows, output_dir, timestamp)
                    current_map = instance["map_name"]
                    _, _, free = read_map(maps[current_map])
                    graph = grid_graph(free)
                    del free
                    print(f"\nMap: {current_map}", flush=True)
                for algorithm in pending:
                    row = run_algorithm(instance, algorithm, graph, time_limit)
                    if row["solved"]:
                        previous = costs.setdefault(instance["id"], row["final_cost"])
                        if previous != row["final_cost"]:
                            row.update(status="error", solved=False, optimal=False,
                                       capped_runtime_sec=time_limit,
                                       error=f"Optimal costs disagree: {previous} vs {row['final_cost']}")
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=list(row))
                        if out.tell() == 0:
                            writer.writeheader()
                    writer.writerow(row)
                    out.flush()
                    rows.append(row)
                    print(f"[{len(rows)}/{total_runs}] {instance['id']} | {algorithm:14s} | "
                          f"{row['status']:16s} | {row['runtime_sec']:8.3f}s | "
                          f"cost={row['final_cost']} | BP={row['bypass_successes']} | "
                          f"merges={row['merges']} | "
                          f"max_group={row['max_meta_agent_size']} | "
                          f"suffix_hits={row['timeless_suffix_cache_hits'] or 0}", flush=True)
                    if row["status"] == "error":
                        raise RuntimeError(f"{instance['id']} / {algorithm}: {row['error']}")
    finally:
        save_summaries(rows, output_dir, timestamp)
        print(f"Saved {len(rows)}/{total_runs} runs to {results_path}", flush=True)


if __name__ == "__main__":
    run_benchmark(CONFIG)
