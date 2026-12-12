#!/usr/bin/env python3
"""Four-way random-grid scaling: CBS and CBS*, with and without bypass.

Generate independent instances for each agent count. All four solvers receive
identical inputs. Edit the settings below and run this script from the repository root.
All individual runs and detailed metrics are saved in one CSV. Individual run
status, runtime, optimal objective cost and merges are printed, followed by completion counts, mean capped
runtime and mean merges for each N (plus errors/warnings).
Scenario seeds are fixed by agent count and instance number, so extending the
agent-count list or increasing NUM_INSTANCES preserves existing scenarios.
The reserved seeds reproduce the latest 15-trial sweep for N=5..14, not the
earlier 10-trial pilot. The solver modules use cbs_without_bypass.py, cbs.py,
cbs_star_without_bypass.py and cbs_star.py (bypassing is the default).
"""
from __future__ import annotations

import csv
import inspect
import json
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

from cbs_without_bypass import CBSWithoutBypass
from cbs import CBS
from cbs_star_without_bypass import CBSStarWithoutBypass
from cbs_star import CBSStar

# ============================================================================
# AGENT-SCALING BENCHMARK SETTINGS -- edit here; no command-line arguments.
# ============================================================================
ROWS = 10
COLS = 10
OBSTACLE_DENSITY = 0.2
N_VALUES = list(range(5, 15))  # 5, 6, ..., 14 agents.
NUM_INSTANCES = 15
RANDOM_SEED = 0
TIMEOUT_SECONDS = 30.0
OBJECTIVE = 'sum_of_loss'  # Supported by both optimized solvers.

ALGORITHMS = ('CBS', 'CBS + Bypass', 'CBS*', 'CBS* + Bypass')
RESULTS_DIR = Path(__file__).resolve().parent / 'results'
OUTPUT_PREFIX = 'random_grid_agent_scaling_ablation_four_way'
MAX_GENERATION_ATTEMPTS = 400
# ============================================================================

SOLVERS = {'CBS': CBSWithoutBypass, 'CBS + Bypass': CBS,
           'CBS*': CBSStarWithoutBypass, 'CBS* + Bypass': CBSStar}
CBS_STAR_POLICIES = {
    'CBS* + Bypass': 'recurring_conflict_pair_restart_early_bypass',
    'CBS*': 'recurring_conflict_pair_restart_no_bypass',
}
METRICS = (
    'final_cost', 'ct_expansions', 'low_level_expansions', 'total_expansions',
    'low_level_calls', 'low_level_cache_hits', 'low_level_cache_misses',
    'low_level_time_sec', 'merges', 'merge_replan_successes',
    'merge_replan_failures', 'merge_sizes', 'max_meta_agent_size',
    'merge_low_level_time_sec', 'loop_detection_time_sec',
    'restarts', 'merge_policy', 'joint_low_level_calls',
    'joint_low_level_cache_hits', 'joint_low_level_cache_misses',
    'joint_low_level_expansions', 'joint_low_level_time_sec',
    'uncached_joint_low_level_time_sec',
    'bypass_attempts', 'bypass_successes', 'bypass_dead_end_prunes',
    'merge_opportunities', 'bypass_merge_deferrals',
    'bypass_low_level_calls', 'bypass_low_level_expansions',
    'bypass_low_level_time_sec', 'bypass_conflict_count_calls',
    'bypass_conflict_count_time_sec',
)
FIELDS = (
    'num_agents', 'instance', 'seed', 'algorithm', 'status', 'solved',
    'runtime_sec', 'capped_runtime_sec', 'objective', 'time_limit_sec',
    *METRICS, 'map_rows', 'starts', 'goals', 'error',
)


class SolverVersionError(RuntimeError):
    """Stop the benchmark if it is using the wrong CBS* implementation."""


def check_restart_info(info, n_agents, algorithm):
    """Reject a stale solver and inconsistent global-partition/work counters."""
    if info.get('merge_policy') != CBS_STAR_POLICIES[algorithm]:
        raise SolverVersionError(
            f'Expected {algorithm} policy {CBS_STAR_POLICIES[algorithm]!r}, '
            f'got {info.get("merge_policy")!r}. Check the printed solver path.')
    merges = info.get('merges')
    if type(merges) is not int or not 0 <= merges <= max(0, n_agents - 1):
        raise SolverVersionError(
            f'Invalid global merge count {merges!r} for {n_agents} agents.')
    restarts = info.get('restarts')
    if type(restarts) is not int or not 0 <= restarts <= merges:
        raise SolverVersionError(f'Invalid completed restart count {restarts!r}.')
    max_group = info.get('max_meta_agent_size')
    if type(max_group) is not int or not 1 <= max_group <= n_agents:
        raise SolverVersionError(f'Invalid largest meta-agent size {max_group!r}.')
    partition = info.get('final_partition')
    if not isinstance(partition, list) or not partition or any(not group for group in partition):
        raise SolverVersionError('Missing or invalid final global partition.')
    agents = [agent for group in partition for agent in group]
    if (len(agents) != n_agents or len(set(agents)) != n_agents
            or len(partition) != n_agents - merges
            or max(map(len, partition)) != max_group):
        raise SolverVersionError('Merge/restart/group statistics disagree with the final partition.')
    counter_names = ('bypass_attempts', 'bypass_successes', 'merge_opportunities',
                     'bypass_merge_deferrals', 'joint_low_level_calls',
                     'joint_low_level_cache_hits', 'joint_low_level_cache_misses')
    for name in counter_names:
        if type(info.get(name)) is not int or info[name] < 0:
            raise SolverVersionError(f'Missing or invalid counter {name}: {info.get(name)!r}.')
    if (info['bypass_successes'] > info['bypass_attempts']
            or info['bypass_merge_deferrals'] > info['bypass_successes']
            or merges + info['bypass_merge_deferrals'] > info['merge_opportunities']):
        raise SolverVersionError('Bypass and merge-opportunity counters are inconsistent.')
    if algorithm == 'CBS*':
        for name in ('bypass_attempts', 'bypass_successes', 'bypass_merge_deferrals',
                     'bypass_dead_end_prunes', 'bypass_low_level_calls',
                     'bypass_low_level_expansions', 'bypass_low_level_time_sec',
                     'bypass_conflict_count_calls', 'bypass_conflict_count_time_sec'):
            if info.get(name) != 0:
                raise SolverVersionError(f'No-bypass variant has invalid {name}: {info.get(name)!r}.')
    if info['joint_low_level_calls'] != info['joint_low_level_cache_hits'] + info['joint_low_level_cache_misses']:
        raise SolverVersionError('Joint calls do not equal joint cache hits plus misses.')


def verify_restart_solver():
    """Show the actual loaded class and check its policy before the full sweep."""
    for algorithm in ALGORITHMS:
        if algorithm not in CBS_STAR_POLICIES:
            continue
        cls = SOLVERS[algorithm]
        # A conflicting swap on two vertices exercises merging as well as
        # bypass accounting. No solution exists for this tiny instance.
        graph = {0: [1], 1: [0]}
        solution, info = cls(graph, {0: 0, 1: 1}, {0: 1, 1: 0},
                             objective=OBJECTIVE, max_runtime_sec=2.0).solve()
        check_restart_info(info, 2, algorithm)
        if solution is not None or info.get('status') != 'no_solution' or info['merges'] != 1:
            raise SolverVersionError(f'{algorithm} failed the restart/unsolvability preflight.')
        if algorithm == 'CBS* + Bypass' and info['bypass_attempts'] <= 0:
            raise SolverVersionError('CBS* with bypass did not attempt a bypass.')
        print(f'{algorithm} merge policy: {info["merge_policy"]}', flush=True)


def instance_seed(n_agents, instance):
    """Stable seed for a zero-based instance, preserving the latest 15-trial sweep.

    Reserve seeds RANDOM_SEED + 0..149 for N=5..14, 15 trials per N:
    RANDOM_SEED + (n_agents - 5) * 15 + instance. This matches the latest
    15-trial sweep, not the earlier 10-trial pilot. Other cases use the
    existing injective pairing above RANDOM_SEED + 1000.
    Neither N_VALUES ordering nor NUM_INSTANCES affects a scenario's seed.
    """
    if type(n_agents) is not int or n_agents <= 0:
        raise ValueError('Agent count must be a positive integer.')
    if type(instance) is not int or instance < 0:
        raise ValueError('Instance number must be a nonnegative integer.')
    if 5 <= n_agents <= 14 and 0 <= instance < 15:
        return RANDOM_SEED + (n_agents - 5) * 15 + instance
    pair_sum = n_agents + instance
    return RANDOM_SEED + 1000 + pair_sum * (pair_sum + 1) // 2 + instance


def random_connected_instance(rng, height, width, obstacle_fraction, n):
    """Return grid rows, adjacency list, starts and assigned goals.

    Match the CBS-GASP sampling convention: exact obstacle count, distinct
    starts, distinct goals, disjoint start/goal sets in one connected component.
    Unlike CBS-GASP, there are N individually assigned goals for N agents.
    """
    total = height * width
    blocked_count = round(total * obstacle_fraction)
    if 2 * n > total - blocked_count:
        raise ValueError(f'N={n} requires {2*n} distinct free cells.')
    for _ in range(MAX_GENERATION_ATTEMPTS):
        blocked = set(rng.sample(range(total), blocked_count))
        rows = tuple(''.join('#' if r * width + c in blocked else '.'
                             for c in range(width)) for r in range(height))
        free = [(r, c) for r in range(height) for c in range(width)
                if rows[r][c] == '.']
        free_set = set(free)
        graph = {v: [u for u in ((v[0]-1, v[1]), (v[0]+1, v[1]),
                                 (v[0], v[1]-1), (v[0], v[1]+1))
                     if u in free_set] for v in free}
        component = {rng.choice(free)}
        stack = list(component)
        while stack:
            for u in graph[stack.pop()]:
                if u not in component:
                    component.add(u)
                    stack.append(u)
        if len(component) < 2 * n:
            continue
        positions = rng.sample(sorted(component), 2 * n)
        starts = dict(enumerate(positions[:n]))
        goals = dict(enumerate(positions[n:]))
        return rows, graph, starts, goals
    raise RuntimeError(f'Could not generate connected placement for N={n}.')


def validate_solution(solution, graph, starts, goals, reported_cost):
    """Independently check moves, collisions, and the configured objective."""
    paths = {}
    for group, path in solution.items():
        if isinstance(group, int):
            if group in paths:
                raise ValueError('Duplicate agent')
            paths[group] = list(path)
        else:
            members = sorted(group)
            if not members or any(len(q) != len(members) for q in path):
                raise ValueError('Invalid joint path')
            for i, agent in enumerate(members):
                if agent in paths:
                    raise ValueError('Duplicate agent')
                paths[agent] = [q[i] for q in path]
    if set(paths) != set(starts):
        raise ValueError('Incorrect agent coverage')
    loss = soc = 0
    for a, path in paths.items():
        if not path or path[0] != starts[a] or path[-1] != goals[a]:
            raise ValueError(f'Incorrect endpoints for agent {a}')
        if any(v not in graph for v in path):
            raise ValueError('Path outside graph')
        for u, v in zip(path, path[1:]):
            if u != v and v not in graph[u]:
                raise ValueError('Illegal move')
            loss += int(not (u == v == goals[a]))
        soc += max((t + 1 for t, v in enumerate(path) if v != goals[a]), default=0)
    horizon = max(len(p) - 1 for p in paths.values())
    prev = None
    for t in range(horizon + 1):
        current = {a: p[min(t, len(p) - 1)] for a, p in paths.items()}
        if len(set(current.values())) != len(current):
            raise ValueError(f'Vertex conflict at time {t}')
        if prev is not None:
            edges = set()
            for a, v in current.items():
                u = prev[a]
                if u != v and (v, u) in edges:
                    raise ValueError(f'Edge swap at time {t-1}')
                edges.add((u, v))
        prev = current
    objective = OBJECTIVE.lower()
    actual = {'sum_of_loss': loss, 'soc': soc, 'makespan': horizon}[objective]
    if actual != reported_cost:
        raise ValueError(f'Solution cost mismatch: reported={reported_cost}, computed={actual}')


def run_algorithm(algorithm, graph, starts, goals):
    """Use the current repository's native cooperative solver time limit."""
    started = time.perf_counter()
    try:
        solver = SOLVERS[algorithm](graph, starts, goals, objective=OBJECTIVE,
                                    max_runtime_sec=TIMEOUT_SECONDS)
        solution, info = solver.solve()
        elapsed = time.perf_counter() - started
        if algorithm in CBS_STAR_POLICIES:
            check_restart_info(info, len(starts), algorithm)
        if algorithm == 'CBS + Bypass':
            if info.get('merges') != 0 or info.get('restarts') != 0 or info.get('max_meta_agent_size') != 1:
                raise SolverVersionError('CBS + Bypass performed a merge or restart.')
        status = info['status']
        if solution is not None:
            validate_solution(solution, graph, starts, goals, info['final_cost'])
        record = {key: info.get(key) for key in METRICS}
        record['restarts'] = info.get('restarts', 0)
        record['merge_sizes'] = json.dumps(info.get('merge_sizes', []))
        record.update(status=status, solved=solution is not None,
                      runtime_sec=elapsed,
                      capped_runtime_sec=(TIMEOUT_SECONDS if status == 'timeout'
                                          else elapsed), error='')
        return record
    except SolverVersionError:
        raise  # Do not continue a scaling sweep with the wrong implementation.
    except Exception as exc:
        return dict(status='error', solved=False,
                    runtime_sec=time.perf_counter()-started,
                    capped_runtime_sec=None, error=repr(exc))


def print_summary(n, records):
    """Report completion counts, capped runtime and merges in compact columns."""
    headers = ('Algorithm', 'Completed', 'Mean capped (s)', 'Mean merges')
    table = []
    for algorithm in ALGORITHMS:
        rows = [r for r in records if r['algorithm'] == algorithm]
        completed = sum(r['solved'] or r['status'] in
                        ('no_solution', 'no_solution_at_root') for r in rows)
        capped = [r['capped_runtime_sec'] for r in rows
                  if r['capped_runtime_sec'] is not None]
        merges = [r['merges'] for r in rows if r.get('merges') is not None]
        mean_time = f'{statistics.mean(capped):.3f}' if capped else 'n/a'
        mean_merges = f'{statistics.mean(merges):.2f}' if merges else 'n/a'
        table.append((algorithm, f'{completed}/{len(rows)}', mean_time, mean_merges))
    widths = [max(len(row[i]) for row in [headers, *table])
              for i in range(len(headers))]

    def format_row(row):
        return ' '.join([row[0].ljust(widths[0]),
                         *(value.rjust(width) for value, width in zip(row[1:], widths[1:]))])

    print(f'\nSummary for N={n}', flush=True)
    print(format_row(headers), flush=True)
    print('-' * (sum(widths) + len(widths) - 1), flush=True)
    for row in table:
        print(format_row(row), flush=True)


def main():
    if ROWS <= 0 or COLS <= 0 or NUM_INSTANCES <= 0 or TIMEOUT_SECONDS <= 0:
        raise ValueError('Grid size, instance count and timeout must be positive.')
    if not 0 <= OBSTACLE_DENSITY < 1:
        raise ValueError('Obstacle density must be in [0,1).')
    if not N_VALUES or N_VALUES != sorted(set(N_VALUES)) or min(N_VALUES) <= 0:
        raise ValueError('N_VALUES must be positive, unique and increasing.')
    if 2 * max(N_VALUES) > ROWS * COLS - round(ROWS * COLS * OBSTACLE_DENSITY):
        raise ValueError('Not enough free cells for disjoint starts and goals.')
    if not ALGORITHMS or any(a not in SOLVERS for a in ALGORITHMS):
        raise ValueError(f'Choose from {tuple(SOLVERS)}.')

    for algorithm in ALGORITHMS:
        print(f'{algorithm} solver file: {Path(inspect.getfile(SOLVERS[algorithm])).resolve()}', flush=True)
    verify_restart_solver()
    if 'CBS + Bypass' in ALGORITHMS:
        graph = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
        solution, info = CBS(graph, {0: 0, 1: 1}, {0: 1, 1: 0},
                                      objective=OBJECTIVE, max_runtime_sec=2.0).solve()
        if (solution is None or info.get('merges') != 0 or info.get('restarts') != 0
                or info.get('bypass_attempts', 0) <= 0):
            raise SolverVersionError('CBS + Bypass failed its no-merge/bypass preflight.')
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = RESULTS_DIR / f'{OUTPUT_PREFIX}_{timestamp}.csv'
    print(f'Grid={ROWS}x{COLS}, obstacles={OBSTACLE_DENSITY:.0%}, '
          f'agent counts={N_VALUES}, instances per N={NUM_INSTANCES}, '
          f'timeout={TIMEOUT_SECONDS:g}s, objective={OBJECTIVE}')
    print(f'Output: {output}')
    algorithm_width = max(map(len, ALGORITHMS))
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for n_index, n in enumerate(N_VALUES):
            records = []
            print(f'\n{"="*51}\nN={n} ({n_index+1}/{len(N_VALUES)})\n{"="*51}', flush=True)
            for instance in range(NUM_INSTANCES):
                seed = instance_seed(n, instance)
                rows, graph, starts, goals = random_connected_instance(
                    random.Random(seed), ROWS, COLS, OBSTACLE_DENSITY, n)
                paired = []
                for algorithm in ALGORITHMS:
                    result = run_algorithm(algorithm, graph, starts, goals)
                    row = dict(num_agents=n, instance=instance+1, seed=seed,
                               algorithm=algorithm, objective=OBJECTIVE,
                               time_limit_sec=TIMEOUT_SECONDS,
                               map_rows=json.dumps(rows), starts=json.dumps(starts),
                               goals=json.dumps(goals), **result)
                    writer.writerow(row)
                    f.flush()  # Preserve completed runs if interrupted.
                    records.append(row)
                    paired.append(row)
                    merge_count = row.get('merges')
                    cost = row.get('final_cost') if row['solved'] else None
                    print(f'[{instance+1:02}/{NUM_INSTANCES}] {algorithm:<{algorithm_width}} '
                          f'{row["status"]:<8} time={row["runtime_sec"]:.4f}s '
                          f'cost={cost if cost is not None else "n/a"} '
                          f'merges={merge_count if merge_count is not None else "n/a"}',
                          flush=True)
                    if row['status'] == 'error':
                        print(f'WARNING: {algorithm}, N={n}, seed={seed}: '
                              f'{row["error"]}', flush=True)
                costs = {r['final_cost'] for r in paired if r['solved']}
                if len(costs) > 1:
                    print(f'WARNING: different solution costs for N={n}, seed={seed}', flush=True)
                if any(r['solved'] for r in paired) and any(
                        r['status'] in ('no_solution', 'no_solution_at_root') for r in paired):
                    print(f'WARNING: inconsistent feasibility for N={n}, seed={seed}', flush=True)
            print_summary(n, records)
    print(f'\nCombined results CSV: {output.resolve()}')
    return output


if __name__ == '__main__':
    main()
