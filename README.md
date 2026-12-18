# CBS* with composition

Keep all five solver modules together on the Python import path. The public entry point and default sum-of-loss objective are unchanged. Only the standard library is required.

```python
from cbs_star import CBSStar

graph = {0: [1, 2], 1: [0, 3], 2: [0, 3], 3: [1, 2]}
solver = CBSStar(graph, {0: 0, 1: 1}, {0: 1, 1: 0}, objective="SOC")
paths, info = solver.solve()
print(info["status"], info.get("final_cost"), paths)
```

The constructor accepts `max_runtime_sec` as a duration in seconds. Internal helpers take `time_limit`, an absolute `perf_counter()` cutoff shared by the entire search. Use `None` for unlimited runtime.

## Architecture

CBSStar is a standalone class. It constructs a LowLevelSearch planner and a ConflictHandler helper once per instance. Each solve creates its own RuntimeStats. When updating an older checkout, remove cbs_star_soc.py and cbs_star_single_agent.py. Both searches now belong to LowLevelSearch. No helper inherits from another or holds a reference to the solver. Each _search call owns a local OPEN priority queue in cbs_star.py. The solver owns the algorithm and calls the helpers explicitly.

The forwarding methods on CBSStar have been removed. Code accessing private cache fields on CBSStar must migrate to solver.planner.cache.stats() or the returned diagnostics.

## Low-level search

All objectives use `solver.planner.plan(meta_agent, constraints, time_limit)`. The planner chooses the search based on the problem objective and the size of the meta-agent.

- SOL and makespan use `_single_agent_search` for singletons and `_joint_search` for merged groups.
- SOC uses `_soc_search` for either group size. A settlement mask records which agents must remain at their goals.
- The two joint searches share `_shortest_path_no_time` and its suffix cache. The mask is part of the cache key.

## Reading the code

- cbs_star.py contains Algorithm 1 in _search and _replan_and_bypass, plus Algorithm 2 in `_detect_joint_loop`. The recurrence check precedes the loop scan.
- cbs_star_low_level_search.py contains Algorithm 3 and timeless joint A*. It reuses the exact suffix cost returned by A*. It also handles constraints, joint moves and path reconstruction.
  - `LowLevelCache` in the same file stores plans and suffixes. `LowLevelSearch.plan` checks the cache before searching and saves completed paths and proven failures. Timeouts are never cached.
- cbs_star_mapf_problem.py defines MAPFProblem, path costs and heuristics.
- cbs_star_conflict_handler.py handles first conflicts, spatial signatures, constraints and conflict counting.
- cbs_star_runtime_stats.py collects counters, timings and merge history. CBSStar manages OPEN, planning, conflict checks, timeouts, tracing and results.

### Type imports

Import types directly from the module that defines them.

| Module | Types |
|---|---|
| `cbs_star` | `CTNode` |
| `cbs_star_conflict_handler` | `Conflict`, `Constraint`, `ConflictSignature` |
| `cbs_star_low_level_search` | `ConstraintIndex` |
| `cbs_star_mapf_problem` | `Vertex`, `MetaAgent`, `JointConfig`, `SinglePath`, `JointPath`, `InternalPath`, `SearchTimeout` |

## Child costs

For SOL and SOC, each feasible split child replaces exactly one group path. Its cost is the parent cost minus the old group cost plus the new group cost. Both group costs are already available from the bypass test. Makespan still uses the maximum over all paths. Initial roots and restart roots use the full objective.

## Cleanup and benchmark impact

The bypass trials already solve both split subproblems whenever no bypass succeeds. Algorithm 1 now inserts the feasible children directly. A restart reuses unaffected unconstrained root paths. The old code usually served these redundant requests from cache. This reduces calls and cache hits, with no expected reduction in low-level expansions from these changes alone.

The legacy conflict_low_level_calls, conflict_low_level_expansions and conflict_low_level_time_sec fields stay zero. Child planning is charged to bypass_low_level_* and root_low_level_* covers initial planning only. Verbose messages changed. Regenerate benchmarks before comparing call counts or timings. Joint path cost now delegates to path_cost. No entire private search routine was identified as unused. The merge_and_restart argument is retained for compatibility.

## Verification

Run `python -m unittest -v` in this directory. Eleven tests cover cache behavior, cost objectives, merging, restart, bypass, loop bounds, constrained planning, repeated solves, timeout and infeasibility.

For the optional differential check, copy the original uploaded script here as old.py and run `python compare_original.py`. The seed generates 300 small connected graphs with two or three agents, each tested under three objectives. The comparison checks exact paths, statuses, costs, partitions, CT expansions, generated nodes, merge histories, bypass successes, low-level expansions and diagnostic keys. This checks parity with the original implementation on these instances. It does not independently prove optimality or reproduce the paper's full benchmarks.

## Method visibility

Use `CBSStar.solve()` for high-level search and `LowLevelSearch.plan()` for constrained planning. The internal methods `_detect_joint_loop`, `_low_level_search` and `_shortest_path_no_time` follow the same naming convention as the other private search helpers. Public cost and path conversion utilities remain available on `MAPFProblem`.

## Migrating helper calls

The CBSStar constructor and solve() are unchanged. For direct helper access use the owning component.

| Former solver method | Replacement |
|---|---|
| solution_cost, path_cost, transition_cost, heuristic, timed_out | Same method on solver.problem |
| find_first_conflict, count_conflicts, constraint_from_conflict, spatial_conflict_signature | Same method on solver.conflict_handler |
| low_level_search(meta_agent, constraints, time_limit) | solver.planner.plan(meta_agent, constraints, time_limit) returns internal path, expansions, status and cache-hit flag |
| shortest_path_no_time | Timeless suffix planning is internal to the planner. Use solver.planner.plan for complete paths. |

Internal singleton paths contain vertices. Public paths contain joint configurations.
Use solver.problem.export_path(meta_agent, path) on a successful internal path to obtain the public format.
Conflict routines expect internal paths. Use solver.problem.solution_cost(paths) on the public solution returned by solve().

## Descriptive names

The CBSStar constructor and solve() are unchanged. Update keyword arguments and direct field access if you use the internal modules.

| Previous name | Current name |
|---|---|
| m, C | meta_agent, constraints |
| CTNode.M, CTNode.C, CTNode.Pi | partition, constraints, paths |
| q, q_start, q_goal, q_next | configuration, start_configuration, goal_configuration, next_configuration |
| t | time_step |
| Constraint.u, Constraint.v | source, target |
| Conflict.a1, Conflict.a2 | first_agent, second_agent |
| Conflict.u1, Conflict.v1, Conflict.u2, Conflict.v2 | first_source, first_target, second_source, second_target |

A* retains g (cost so far), h (estimated remaining cost) and f (estimated total cost). Verbose traces use the new field names.

## Updating imports and helper calls

The CBSStar constructor, solve(), planner.plan(), objective names and statistics keys are unchanged.
Replace the old modules when updating an existing checkout.

| Previous name | Current name |
|---|---|
| cbs_star_search_problem.SearchProblem | cbs_star_mapf_problem.MAPFProblem |
| cbs_star_search_cache.SearchCache | cbs_star_low_level_search.LowLevelCache |
| problem.delta | problem.transition_cost |
| problem.singleton_cost | problem.single_agent_transition_cost |
| problem.agents_of | problem.ordered_agents |
| problem.start_config, problem.goal_config | problem.start_configuration, problem.goal_configuration |
| problem.location | problem.configuration_at |
| problem.dist_to_goal | problem.distances_to_goal |
| safe_terminal_indexed, reconstruct | LowLevelSearch._can_wait_at_goal, LowLevelSearch._reconstruct_path |

Direct callers of cache suffix methods should use the keyword cache_key instead of key.
The separate single-file CBS baseline uses MAPFProblem and CachedSearchResult.
