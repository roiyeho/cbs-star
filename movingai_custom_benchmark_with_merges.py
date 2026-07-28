from __future__ import annotations

"""
Run configurable MAPF benchmarks on MovingAI-format maps and scenarios.

The script supports both official MovingAI benchmark data and user-provided
maps/scenarios that use the same ``.map`` and ``.scen`` formats. For every
selected scenario file and agent count ``k``, the first ``k`` start/goal pairs
are used. The solver set, maps, scenario numbers, agent counts, timeout, and
output paths are configured in the ``CONFIG`` dictionary below.

The script is intentionally self-running: edit ``CONFIG`` and press Run in
VS Code, or execute the file normally with Python. No command-line arguments
are required. Official MovingAI archives can still be downloaded automatically
when requested files are missing.
"""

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
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


Vertex = Tuple[int, int]

MOVINGAI_MAPF_BASE_URL = "https://movingai.com/benchmarks/mapf"
OFFICIAL_ARCHIVES = {
    "maps": "mapf-map.zip",
    "random": "mapf-scen-random.zip",
    "even": "mapf-scen-even.zip",
}
DOWNLOAD_USER_AGENT = "CBSStar-MovingAI-Benchmark/1.0"

BENCHMARK_MAPS = [
    #"empty-16-16",
    #"empty-32-32",
    "random-32-32-10",  # (1)
    #"random-32-32-20", 
    #"random-64-64-20",
    #"room-32-32-4",  # CBS/CBS* first
    "warehouse-20-40-10-2-1",  # (2)
    #"warehouse-20-40-10-2-2",  # CBS/CBS* first
    #"maze-32-32-2",
    #"maze-128-128-1",
    #"den312d",
    "den520d",    # (3)
    #"ost003d"     # CBS/CBS* first  -> with k = 20, CBS timeouts
    #"brc202d",    # CBS/CBS* first
    #"orz900d"
]

# Map-specific agent counts. Add an entry for every selected map when
# CONFIG["agent_counts"] is None. A common override can instead be supplied
# through CONFIG["agent_counts"].
AGENT_COUNTS_BY_MAP: Dict[str, List[int]] = {
    "empty-16-16": [25],
    "empty-32-32": [25],
    "empty-48-48": [30],
    #"random-32-32-10": list(range(5, 31, 5)), 
    "random-32-32-10": list(range(5, 41, 5)),
    #"random-32-32-20": list(range(50, 401, 50)),    
    "random-32-32-20": [40],
    #"random-64-64-20": list(range(50, 1001, 50)),
    "random-64-64-20": [40],
    "room-32-32-4": [18],
    #"warehouse-20-40-10-2-1": list(range(50, 1001, 50)),
    #"warehouse-20-40-10-2-1": list(range(5, 41, 5)),
    #"warehouse-20-40-10-2-1": list(range(5, 31, 5)), 
    "warehouse-20-40-10-2-1": list(range(5, 41, 5)),
    "warehouse-20-40-10-2-2": list(range(5, 41, 5)),
    "maze-32-32-2": [13],
    #"maze-128-128-1": list(range(50, 1001, 50)),
    "maze-128-128-1": [6],
    #"brc202d": list(range(50, 1001, 50)),
    "den312d": list(range(5, 41, 5)),
    #"den520d": list(range(5, 31, 5)), 
    "den520d": list(range(5, 41, 5)),
    "ost003d": list(range(5, 41, 5)),
    #"brc202d": list(range(5, 41, 5)),
    "brc202d": [25],
    "orz900d": [10]
}
SCENARIO_NUMBERS = list(range(1, 26))
#SCENARIO_NUMBERS = list(range(1, 6))
#SCENARIO_NUMBERS = list(range(1, 16))

ALGORITHMS = [
    "CBS",
    "CBS*",
    "LaCAM",
    "LaCAM*",
    "EPEA*",
    "ODrM*",
]


# ============================================================
# Self-running configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# Edit only this dictionary, then press Run in VS Code.
CONFIG = {
    # The official archives are downloaded here when they are not already
    # present. Change this path if you already keep MovingAI data elsewhere.
    "benchmark_dir": SCRIPT_DIR / "data" / "movingai",

    # Maps to benchmark. These may be official MovingAI maps or custom maps
    # stored below benchmark_dir.
    "maps": BENCHMARK_MAPS.copy(),

    # Keep this as None to use AGENT_COUNTS_BY_MAP. Set a list such as
    # [5, 10, 15] to use the same counts for every selected map.
    "agent_counts": None,

    # Scenario family and selected scenario numbers. With strict numbering
    # disabled, nonstandard custom filenames are selected by sorted position.
    "scenario_set": "random",
    "scenario_numbers": SCENARIO_NUMBERS.copy(),
    "strict_scenario_numbering": False,

    "algorithms": [
        "CBS",
        "CBS*",
        "LaCAM",
        "LaCAM*",
        "EPEA*",
        "ODrM*",
    ],
    "time_limit": 30.0,
    #"time_limit": 60.0,
    "seed": 0,

    # Computing exact individual four-neighbor shortest paths can be expensive
    # for 1,000-agent instances. It is unnecessary for runtime-only tests.
    "recompute_lower_bound": False,

    # Download the official MovingAI archives when required files are absent.
    "download_if_missing": True,
    "force_download": False,
    "download_timeout": 120.0,

    # Set True to validate and enumerate all instances without running CBS*.
    "dry_run": False,

    # Output files. A timestamp is added unless no_timestamp is True.
    "instances_json": SCRIPT_DIR / "results" / "movingai_instances.json",
    "detailed_csv": SCRIPT_DIR / "results" / "movingai_detailed.csv",
    "summary_csv": SCRIPT_DIR / "results" / "movingai_summary.csv",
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
    # CBS* heuristic counters.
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
# Official MovingAI download support
# ============================================================

def _safe_extract_zip(archive_path: Path, destination: Path) -> None:
    """Extract a zip archive while rejecting path-traversal entries."""
    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()

    try:
        with ZipFile(archive_path) as archive:
            corrupt_member = archive.testzip()
            if corrupt_member is not None:
                raise BadZipFile(
                    f"Corrupt member {corrupt_member!r} in {archive_path}"
                )

            for member in archive.infolist():
                target = (destination / member.filename).resolve()
                if target != destination_root and destination_root not in target.parents:
                    raise ValueError(
                        f"Unsafe archive member {member.filename!r} in {archive_path}"
                    )

            archive.extractall(destination)
    except BadZipFile as exc:
        raise BadZipFile(f"Invalid MovingAI archive: {archive_path}") from exc


def _download_archive(
    archive_name: str,
    destination: Path,
    timeout_sec: float,
    force: bool,
) -> Path:
    """Download one official archive atomically and verify it as a zip."""
    archive_dir = destination / "_archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_path = archive_dir / archive_name

    if archive_path.is_file() and archive_path.stat().st_size > 0 and not force:
        try:
            with ZipFile(archive_path) as archive:
                if archive.testzip() is None:
                    return archive_path
        except BadZipFile:
            pass

    url = f"{MOVINGAI_MAPF_BASE_URL}/{archive_name}"
    partial_path = archive_path.with_suffix(archive_path.suffix + ".part")
    partial_path.unlink(missing_ok=True)

    print(f"Downloading {url}")
    request = Request(url, headers={"User-Agent": DOWNLOAD_USER_AGENT})
    try:
        with urlopen(request, timeout=timeout_sec) as response, partial_path.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    except Exception as exc:
        partial_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc

    try:
        with ZipFile(partial_path) as archive:
            corrupt_member = archive.testzip()
            if corrupt_member is not None:
                raise BadZipFile(f"Corrupt member {corrupt_member!r}")
    except BadZipFile as exc:
        partial_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file is not a valid zip: {url}") from exc

    partial_path.replace(archive_path)
    return archive_path


def _required_scenario_archives(requested_set: str) -> List[str]:
    if requested_set == "even":
        return ["even"]
    if requested_set == "any":
        return ["random", "even"]
    # Both "random" and "auto" use the official random archive first.
    return ["random"]


def ensure_official_benchmark_data(
    root: Path,
    map_names: Sequence[str],
    requested_set: str,
    download_if_missing: bool,
    force_download: bool,
    timeout_sec: float,
) -> None:
    """Ensure that every selected map and its requested scenarios are present."""
    if timeout_sec <= 0:
        raise ValueError("download_timeout must be positive")

    if root.exists() and not root.is_dir():
        raise NotADirectoryError(f"Benchmark path is not a directory: {root}")
    if not root.exists():
        if not download_if_missing and not force_download:
            raise FileNotFoundError(f"Benchmark directory does not exist: {root}")
        root.mkdir(parents=True)

    missing_maps: List[str] = []
    missing_scenarios: List[str] = []

    for map_name in map_names:
        try:
            locate_unique_map(root, map_name)
        except FileNotFoundError:
            missing_maps.append(map_name)

        try:
            locate_scenarios(root, map_name, requested_set=requested_set)
        except FileNotFoundError:
            missing_scenarios.append(map_name)

    if not force_download and not missing_maps and not missing_scenarios:
        return

    if not download_if_missing and not force_download:
        details = []
        if missing_maps:
            details.append(f"missing maps: {missing_maps}")
        if missing_scenarios:
            details.append(f"missing scenarios: {missing_scenarios}")
        raise FileNotFoundError("; ".join(details))

    archive_kinds: List[str] = []
    if force_download or missing_maps:
        archive_kinds.append("maps")
    if force_download or missing_scenarios:
        archive_kinds.extend(_required_scenario_archives(requested_set))

    # Preserve order while eliminating duplicates.
    archive_kinds = list(dict.fromkeys(archive_kinds))
    for kind in archive_kinds:
        archive_path = _download_archive(
            OFFICIAL_ARCHIVES[kind],
            root,
            timeout_sec=timeout_sec,
            force=force_download,
        )
        print(f"Extracting {archive_path.name} into {root}")
        _safe_extract_zip(archive_path, root)

    # Validate the complete selected set after extraction.
    validation_errors: List[str] = []
    for map_name in map_names:
        try:
            locate_unique_map(root, map_name)
            locate_scenarios(root, map_name, requested_set=requested_set)
        except (FileNotFoundError, RuntimeError) as exc:
            validation_errors.append(f"{map_name}: {exc}")

    if validation_errors:
        raise RuntimeError(
            "MovingAI download/extraction completed, but validation failed:\n"
            + "\n".join(f"  {error}" for error in validation_errors)
        )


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
        # Prefer the paper-style random set when available.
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



def official_scenario_number(
    path: Path,
    map_name: str,
    scenario_set: str,
) -> Optional[int]:
    """Return N for the official filename map-set-N.scen, else None."""
    pattern = re.compile(
        rf"^{re.escape(map_name)}-{re.escape(scenario_set)}-(\d+)\.scen$",
        re.IGNORECASE,
    )
    match = pattern.fullmatch(path.name)
    return int(match.group(1)) if match else None


def select_numbered_scenarios(
    scenario_paths: Sequence[Path],
    map_name: str,
    scenario_set: str,
    requested_numbers: Sequence[int],
    strict: bool,
) -> List[Tuple[int, Path]]:
    """Select requested scenario files using generic numbered filenames.

    Standard files are expected to follow ``map-set-N.scen``. When ``strict``
    is False and those numbers cannot be resolved, the naturally sorted files
    are treated as scenarios 1, 2, ...; this supports custom scenario names.
    """
    requested = list(requested_numbers)
    if not requested or any(number <= 0 for number in requested):
        raise ValueError("scenario_numbers must contain positive integers")
    if len(set(requested)) != len(requested):
        raise ValueError("scenario_numbers must not contain duplicates")

    by_number: Dict[int, Path] = {}
    for path in scenario_paths:
        number = official_scenario_number(path, map_name, scenario_set)
        if number is None:
            continue
        if number in by_number:
            raise RuntimeError(
                f"Multiple {scenario_set} scenario files numbered {number} "
                f"were found for {map_name}: {by_number[number]} and {path}"
            )
        by_number[number] = path

    missing = [number for number in requested if number not in by_number]
    if not missing:
        return [(number, by_number[number]) for number in requested]

    if strict:
        raise FileNotFoundError(
            f"Missing numbered {scenario_set} scenario files for {map_name}: "
            f"{missing}. Expected filenames such as "
            f"{map_name}-{scenario_set}-1.scen."
        )

    ordered = sorted(scenario_paths, key=natural_key)
    largest = max(requested)
    if len(ordered) < largest:
        raise FileNotFoundError(
            f"Requested scenario number {largest} for {map_name}, but only "
            f"{len(ordered)} matching scenario files were found."
        )

    return [(number, ordered[number - 1]) for number in requested]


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

    expected_map_name = Path(map_data["path"]).stem.lower()
    for entry in selected:
        scenario_map_name = Path(str(entry["map_token"])).stem.lower()
        if scenario_map_name != expected_map_name:
            raise ValueError(
                f"{scenario_path}:{entry['line_number']}: scenario references "
                f"{entry['map_token']!r}, expected {expected_map_name}.map"
            )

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
    scenario_distance_sum = (
        sum(finite_distances) if len(finite_distances) == k else None
    )

    lower_bound_soc: Optional[int] = None
    lower_bound_source = "not_computed"
    if recompute_lower_bound:
        graph = grid_graph_from_free(map_data["free"])
        individual_distances: List[int] = []
        for agent in range(1, k + 1):
            distance = bfs_distance(graph, starts[agent], goals[agent])
            if distance is None:
                raise ValueError(
                    f"{scenario_path}: agent {agent} cannot individually reach goal"
                )
            individual_distances.append(distance)
        lower_bound_soc = sum(individual_distances)
        lower_bound_source = "four_neighbor_shortest_paths"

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
        "lower_bound_source": lower_bound_source,
        "scenario_distance_sum": scenario_distance_sum,
        "mean_individual_distance": (
            scenario_distance_sum / k
            if scenario_distance_sum is not None and k
            else None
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
        #from cbs_basic import CBS
        #from cbs_optimized import CBS
        from cbs_optimized_sum_of_loss import CBS
        return CBS(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )

    if algorithm_name == "CBS*":
        # Current CBS* implementation used by the unsolvable-instance experiments.
        #from cbs_star_basic import CBSStar
        #from cbs_star_optimized import CBSStar
        #from cbs_star_optimized_lazy_loop_detection import CBSStar
        #from cbs_star_optimized_lazy_loop_detection_nonterminal import CBSStar
        from cbs_star_optimized_lazy_loop_detection_nonterminal_fast import CBSStar
        #from cbs_star_with_heuristics import CBSStar
        #from cbs_star_optimized_merge_policies import CBSStar
        return CBSStar(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )

    if algorithm_name in {"LaCAM", "LaCAM*"}:
        #from mapf_algos.lacam import LaCAM
        from mapf_algos.lacam_solution_timeout import LaCAM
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
        #from mapf_algos.epea_star import EPEAStar
        from mapf_algos.epea_star_sum_of_loss import EPEAStar
        return EPEAStar(
            graph=graph,
            starts=starts,
            goals=goals,
            objective="SOC",
            max_runtime_sec=time_limit_sec,
        )

    if algorithm_name == "ODrM*":
        from mapf_algos.odrm_star import ODrMStar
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
        "scenario_distance_sum": instance["scenario_distance_sum"],
        "lower_bound_soc": lower_bound_soc,
        "lower_bound_source": instance["lower_bound_source"],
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

    extra_stats = ""
    if row["algorithm"] == "CBS*":
        merges = row.get("merges")
        merges_text = str(merges) if merges is not None else "NA"
        extra_stats = f" | merges={merges_text}"

    print(
        f"  {row['algorithm']:12s} | "
        f"status={str(row['status']):12s} | "
        f"solved={'yes' if row['solved'] else 'no ':3s} | "
        f"time={runtime_text:>10s} | "
        f"cost={row['final_cost']} | "
        f"total_exp={row['total_expansions']}"
        f"{extra_stats}"
    )
    if row["status"] == "error":
        print(f"    error: {row['error']}")


# ============================================================
# Main
# ============================================================

def parse_agent_counts_override(values: Optional[Sequence[int]]) -> Optional[List[int]]:
    if values is None:
        return None
    counts = sorted(set(int(value) for value in values))
    if not counts or counts[0] <= 0:
        raise ValueError("agent_counts values must be positive")
    return counts


def validate_config(values: dict) -> None:
    required_keys = {
        "benchmark_dir",
        "maps",
        "agent_counts",
        "scenario_set",
        "scenario_numbers",
        "strict_scenario_numbering",
        "algorithms",
        "time_limit",
        "seed",
        "recompute_lower_bound",
        "download_if_missing",
        "force_download",
        "download_timeout",
        "dry_run",
        "instances_json",
        "detailed_csv",
        "summary_csv",
        "no_timestamp",
    }
    missing = sorted(required_keys - set(values))
    if missing:
        raise KeyError(f"CONFIG is missing required keys: {missing}")

    selected_maps = list(values["maps"])
    if not selected_maps:
        raise ValueError("At least one map must be selected")
    if len(set(selected_maps)) != len(selected_maps):
        raise ValueError("CONFIG['maps'] must not contain duplicates")

    if values["agent_counts"] is None:
        missing_count_maps = [
            map_name
            for map_name in selected_maps
            if map_name not in AGENT_COUNTS_BY_MAP
        ]
        if missing_count_maps:
            raise ValueError(
                "Missing AGENT_COUNTS_BY_MAP entries for selected maps: "
                f"{missing_count_maps}. Add entries or set CONFIG['agent_counts']."
            )

    algorithms = list(values["algorithms"])
    unknown_algorithms = sorted(set(algorithms) - set(ALGORITHMS))
    if unknown_algorithms:
        raise ValueError(f"Unknown algorithms: {unknown_algorithms}")
    if not algorithms:
        raise ValueError("At least one algorithm must be selected")

    scenario_set = str(values["scenario_set"]).lower()
    if scenario_set not in {"random", "even", "auto", "any"}:
        raise ValueError(f"Unknown scenario_set: {scenario_set}")

    if float(values["time_limit"]) <= 0:
        raise ValueError("time_limit must be positive")
    if float(values["download_timeout"]) <= 0:
        raise ValueError("download_timeout must be positive")

    scenario_numbers = [int(value) for value in values["scenario_numbers"]]
    if not scenario_numbers or any(number <= 0 for number in scenario_numbers):
        raise ValueError("scenario_numbers must contain positive integers")
    if len(set(scenario_numbers)) != len(scenario_numbers):
        raise ValueError("scenario_numbers must not contain duplicates")


def run_benchmark(config: dict) -> None:
    """Run the benchmark using only the supplied in-file configuration."""
    values = dict(config)
    validate_config(values)

    time_limit = float(values["time_limit"])
    benchmark_dir = Path(values["benchmark_dir"]).expanduser().resolve()
    selected_maps = list(values["maps"])
    scenario_numbers = [int(value) for value in values["scenario_numbers"]]
    strict_protocol = bool(values["strict_scenario_numbering"])

    ensure_official_benchmark_data(
        root=benchmark_dir,
        map_names=selected_maps,
        requested_set=str(values["scenario_set"]),
        download_if_missing=bool(values["download_if_missing"]),
        force_download=bool(values["force_download"]),
        timeout_sec=float(values["download_timeout"]),
    )

    override_counts = parse_agent_counts_override(values["agent_counts"])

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
    print(
        f"Benchmark configuration: scenario_set={values['scenario_set']}, "
        f"scenario_numbers={scenario_numbers}, timeout={time_limit:g} s"
    )

    if not total_scenarios:
        raise FileNotFoundError(
            f"No .scen files were found below {benchmark_dir}. "
            "MovingAI maps and scenarios are separate downloads."
        )

    for map_index, map_name in enumerate(selected_maps):
        map_path = locate_unique_map(benchmark_dir, map_name)
        all_matching_paths, selected_scenario_set = locate_scenarios(
            benchmark_dir,
            map_name,
            requested_set=str(values["scenario_set"]),
        )
        requested_scenario_set = str(values["scenario_set"]).lower()
        if (
            strict_protocol
            and requested_scenario_set in {"random", "even"}
            and selected_scenario_set != requested_scenario_set
        ):
            raise RuntimeError(
                f"Expected {requested_scenario_set} scenarios for {map_name}, "
                f"but selected {selected_scenario_set!r}"
            )

        selected_scenarios = select_numbered_scenarios(
            all_matching_paths,
            map_name=map_name,
            scenario_set=selected_scenario_set,
            requested_numbers=scenario_numbers,
            strict=strict_protocol,
        )

        print(
            f"Scenario set for {map_name}: {selected_scenario_set}; "
            f"using files {selected_scenarios[0][0]}--"
            f"{selected_scenarios[-1][0]} ({len(selected_scenarios)} files)"
        )
        for _, sample_path in selected_scenarios[:3]:
            print(f"  {sample_path}")

        map_data = parse_movingai_map(map_path)
        graph = grid_graph_from_free(map_data["free"])
        counts = override_counts or AGENT_COUNTS_BY_MAP[map_name]

        print(
            f"\nMap {map_name}: {map_data['width']}x{map_data['height']}, "
            f"free={map_data['num_free_cells']}, "
            f"scenarios={len(selected_scenarios)}, counts={counts}"
        )

        parsed_scenarios = [
            (scenario_number, path, parse_scenario_file(path))
            for scenario_number, path in selected_scenarios
        ]

        for scenario_number, scenario_path, entries in parsed_scenarios:
            for k in counts:
                if len(entries) < k:
                    raise ValueError(
                        f"{scenario_path} has only {len(entries)} rows, but "
                        f"the configured benchmark requires k={k}."
                    )

                instance = build_instance(
                    map_name=map_name,
                    map_data=map_data,
                    scenario_path=scenario_path,
                    scenario_index=scenario_number,
                    entries=entries,
                    k=k,
                    recompute_lower_bound=bool(values["recompute_lower_bound"]),
                )
                all_instances.append({
                    **instance,
                    "starts": {
                        str(agent): list(vertex)
                        for agent, vertex in instance["starts"].items()
                    },
                    "goals": {
                        str(agent): list(vertex)
                        for agent, vertex in instance["goals"].items()
                    },
                })

                mean_distance = instance["mean_individual_distance"]
                mean_distance_text = (
                    f"{mean_distance:.2f}" if mean_distance is not None else "NA"
                )
                print(
                    f"Instance {instance['id']}: "
                    f"LB={instance['lower_bound_soc']}, "
                    f"mean_scen_dist={mean_distance_text}"
                )

                if bool(values["dry_run"]):
                    continue

                for algorithm_name in values["algorithms"]:
                    solver_seed = deterministic_solver_seed(
                        int(values["seed"]),
                        map_index,
                        scenario_number,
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
        "benchmark_protocol": "configurable MovingAI-format MAPF benchmark",
        "benchmark_dir": str(benchmark_dir),
        "maps": selected_maps,
        "agent_counts_by_map": AGENT_COUNTS_BY_MAP,
        "agent_counts_override": override_counts,
        "scenario_set": values["scenario_set"],
        "scenario_numbers": scenario_numbers,
        "strict_scenario_numbering": strict_protocol,
        "instance_definition": "first k rows of each selected scenario file",
        "download_if_missing": bool(values["download_if_missing"]),
        "official_archive_base_url": MOVINGAI_MAPF_BASE_URL,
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
    run_benchmark(CONFIG)


if __name__ == "__main__":
    main()
