# CBS* for Multi-Agent Path Finding

CBS* finds optimal, collision-free paths for agents moving on a graph. It extends Conflict-Based Search (CBS) with joint-loop detection and merge-and-restart so it can also determine when an instance has no solution.

At each time step, an agent can move to a neighboring vertex or wait. Two agents cannot occupy the same vertex at the same time or traverse the same edge in opposite directions during a step. An agent stays at its goal after its path ends.

## Quick start

Keep the five solver modules in the same directory. The solver uses only the Python standard library.

In this example, agent 0 needs to travel from vertex 0 to vertex 3. Agent 1 starts at its goal, vertex 2, which lies on the only route through the corridor. It must step aside to vertex 4 and then return.

```python
from cbs_star import CBSStar

graph = {0: [1], 1: [0, 2], 2: [1, 3, 4], 3: [2], 4: [2]}
starts = {0: 0, 1: 2}
goals = {0: 3, 1: 2}

solver = CBSStar(graph, starts, goals, objective="sum_of_loss", max_runtime_sec=30)
paths, info = solver.solve()

print(info["status"])
if paths is not None:
    print("Cost", info["final_cost"])
    for group, path in paths.items():
        print("Agents", sorted(group), "Path", path)
```

The graph maps each hashable vertex to its neighbors. Both `starts` and `goals` map the same integer agent IDs to vertices. Each move or wait takes one time step.

## Choosing an objective

One optimal solution to the example has agent 0 follow `0 → 1 → 2 → 3` while agent 1 follows `2 → 2 → 4 → 2`.

| Objective | What CBS* minimizes | Example cost |
|---|---|---:|
| `"sum_of_loss"` (default) | Total steps across agents, excluding waits at their own goals | 5 |
| `"SOC"` | Sum of the times at which agents reach their goals for the last time | 6 |
| `"makespan"` | Time when all agents have reached their goals permanently | 3 |

The first wait by agent 1 explains the difference between sum of loss and SOC. The wait is free under sum of loss because agent 1 is at its goal. It counts toward SOC because agent 1 leaves and only settles at time 3.

## Reading the result

`solve()` returns `(paths, info)`. Each key in `paths` is a `frozenset` of agent IDs planned together, called a *meta-agent*. Each value is a list of position tuples starting at time 0. Positions follow ascending agent ID order, even for a group of one.

For example, if agents 0 and 1 are merged, the tuple `(2, 4)` at time 2 means that agent 0 occupies vertex 2 and agent 1 occupies vertex 4.

| `info["status"]` | Meaning |
|---|---|
| `solution` | The solver found an optimal solution. Its cost is in `info["final_cost"]`. |
| `no_solution_at_root` | At least one agent cannot reach its goal even in isolation. |
| `no_solution` | The search established that no collision-free solution exists. |
| `timeout` | The time limit expired. Feasibility remains unknown. |

`paths` is `None` for every status except `solution`. The optional `max_runtime_sec` limits each call to `solve()` in seconds. The default is `None`, which allows unlimited search time.

Each call starts with a fresh queue, caches, and statistics. The `info` dictionary includes `ct_expansions`, `low_level_expansions`, `low_level_cache_hits`, `bypass_successes`, `merges`, and `merge_history`. Use `solve(verbose=True)` to collect the search trace in `info["log"]`.

## How CBS* works

1. **Plan independently.** The root of the constraint tree contains an optimal path for each agent. The solver expands a minimum-cost node and selects its earliest conflict. If there is no conflict, the paths form a solution.
2. **Try a bypass.** The solver replans one conflicting group at a time under a candidate constraint. If a replacement preserves the group cost and reduces the conflict count, the solver adopts the path without adding the constraint.
3. **Check for a joint loop.** When a conflict recurs at the same location or edge, the solver checks whether the two groups repeated a joint configuration since the earliest recorded split for that conflict. If so, it merges the groups and restarts the search with the new partition. Unaffected groups keep their unconstrained root paths.
4. **Split otherwise.** Each feasible trial becomes a child with its corresponding constraint. For sum of loss and SOC, the solver updates the parent cost by replacing the affected group's contribution. For makespan, it takes the maximum path duration.

The low-level planner uses A* to find a path for one agent or a joint path for a merged group. For SOC, it tracks which agents have permanently settled at their goals. Once time-dependent constraints expire, the planner can search without a time coordinate and reuse cached path suffixes.

## Code guide

| File | Responsibility |
|---|---|
| [cbs_star.py](cbs_star.py) | High-level search and joint-loop detection (Algorithms 1 and 2), the OPEN queue, and constraint-tree nodes |
| [cbs_star_low_level_search.py](cbs_star_low_level_search.py) | Low-level planning (Algorithm 3), constraint indexing, joint moves, path reconstruction, and caching |
| [cbs_star_conflict_handler.py](cbs_star_conflict_handler.py) | Conflict detection, conflict counting, and construction of vertex and edge constraints |
| [cbs_star_mapf_problem.py](cbs_star_mapf_problem.py) | Graph and agent data, distance heuristics, path representations, and objective functions |
| [cbs_star_runtime_stats.py](cbs_star_runtime_stats.py) | Search counters, timings, and merge history |

## Tests

Run the CBS* regression tests from the solver directory.

```bash
python -m unittest -v test_cbs_star
```

The tests cover all three objectives, constrained planning, bypasses, joint loops, merging and restarting, cache reuse, repeated solves, timeouts, and infeasible instances.
