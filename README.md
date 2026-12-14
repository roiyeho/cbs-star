# CBS*: Complete Conflict-Based Search for Multi-Agent Path Finding

Research implementation of CBS* and the experimental evaluation accompanying the AAAI-27 paper **Complete Conflict-Based Search for Multi-Agent Path Finding**.

CBS* extends CBS with conflict-specific joint-loop detection and permanent merge-and-restart operations. Helpful bypasses are tried before loop detection and ordinary splitting. The low-level solver uses a finite timeless search after the last applicable temporal constraint and caches reusable optimal results.

## Contents

```text
cbs-star/
├── cbs_star.py                    # CBS*: merge-and-restart
├── cbs.py                         # CBS baseline with helpful bypasses
├── mapf_algos/
│   ├── lacam.py                    # LaCAM and LaCAM*
│   ├── epea_star.py                # EPEA* (sum of loss)
│   └── odrm_star.py                # ODrM*, with iterative traversal fixes
├── benchmark_movingai.py  # MovingAI evaluation
├── unsolvable_benchmark.py        # Six classes of unsolvable instances
├── data/
│   ├── movingai/                  # Ten maps and 250 random scenarios
│   └── unsolvable_instances.json  # Fixed set of 480 unsolvable instances
├── figures/                      # Figure-generation notebooks
├── tests/test_solvers.py          # Small-instance exact oracle tests
├── results/                      # Output directory (initially empty)
└── LICENSE
```

Python 3.10 or newer is required. The solvers, benchmark drivers, and tests use only the Python standard library. Run commands from the repository root. Install optional notebook dependencies only if regenerating figures:

```bash
python -m pip install jupyter matplotlib networkx
```

## Quick check

```bash
python -m unittest discover -s tests -v
```

## Using CBS*

```python
from cbs_star import CBSStar

graph = {"u": ["v"], "v": ["u"]}
starts = {0: "u", 1: "v"}
goals = {0: "v", 1: "u"}
solver = CBSStar(graph, starts, goals, objective="sum_of_loss",
                 max_runtime_sec=30.0)
solution, info = solver.solve()
print(info["status"])  # no_solution
```

Supply an adjacency-list graph with unit-duration moves and waits, distinct starts and distinct goals, and matching agent IDs. `solution` maps each meta-agent (a frozenset of agent IDs) to a joint path; coordinates in each joint configuration follow sorted agent IDs. `info` contains status, cost, expansion counts, and merge statistics. CBS* supports `sum_of_loss` (the paper's evaluation objective), `SOC`, and `makespan`. A time limit may result in `timeout`, which is not a proof of infeasibility. The experimental local-merging mode is not included in this release.

## MovingAI solvable benchmark

The default configuration runs scenarios 1–5 across all ten maps, with 5, 10, ..., 40 agents and all six evaluated algorithms. Each of the five scenario batches comprises 400 instances and 2,400 solver runs. The full experiment comprises 2,000 instances and 12,000 runs. The driver reuses locally available MovingAI maps and scenarios and downloads missing datasets automatically by default (`download_if_missing=True`).

```bash
python benchmark_movingai.py
```

Set `CONFIG["scenario_numbers"]` in the script to `list(range(6, 11))`, then `list(range(11, 16))`, `list(range(16, 21))`, and `list(range(21, 26))` for the remaining batches. The time limit is 30 seconds, including solver initialization, and the seed is 0. The configuration can also be passed programmatically:

```python
from benchmark_movingai import CONFIG, run_benchmark

run_benchmark(dict(CONFIG, scenario_numbers=[1],
                   maps=["empty-32-32"], agent_counts=[5],
                   time_limit=5.0))
```

For validation without solver execution, set `dry_run=True`. The driver writes timestamped detailed, summary and aggregate CSVs and a JSON instance manifest (including the run protocol and source hashes) to `results/movingai/`. It checkpoints results as the experiment progresses. For resumption, use the same scenario batch and `CONFIG["resume_timestamp"]` matching the original timestamp, with identical solver sources and configuration. Errors are retried; completed and timed-out runs are retained. Do not resume a run with a different implementation.

`completed` denotes a timely feasible solution for LaCAM, a timely certified optimal solution for the other solvers, or a timely proof of infeasibility. A LaCAM* timeout incumbent is recorded separately and is not a certified optimal completion. Errors are not treated as valid results. Capped runtime assigns the time limit to incomplete runs.

## Unsolvable benchmark

The default evaluation generates six classes of unsolvable 10-by-10 grid instances, with 5, 10, ..., 40 agents and 10 repetitions per class and agent count (480 instances, 1,920 runs). The four complete solvers are CBS*, LaCAM*, EPEA* and ODrM*. The objective is sum of loss, the seed is 0 and the time limit is 30 seconds.

```bash
python unsolvable_benchmark.py
```

For a small smoke test:

```bash
python unsolvable_benchmark.py --k_min 5 --k_max 5 --reps 1 --time_limit 5
```

The exact benchmark instances are also included in `data/unsolvable_instances.json`. Use `--generate_only` to save the generated instances without running any solver. Output filenames are timestamped by default. `--no_timestamp` uses the exact configured paths (and may overwrite prior outputs). The detailed CSV distinguishes certified infeasibility, timeout, and error; capped runtime is used for aggregation.

## Figures and numerical results

The figure-generation notebooks use detailed CSVs produced by the benchmark drivers. Copy the five complete final MovingAI detailed CSVs into `results/movingai/`, set their filenames in `CSV_FILES` in `figures/SolvableBenchmarksPlot.ipynb`, and run the notebook. Select all 25 scenarios for the final paper figures. By default, incomplete selected batches, overlapping runs, and error rows are rejected. It generates the completion-rate and mean-capped-runtime figures.

`figures/UnsolvableInstancesPlot.ipynb` uses `capped_runtime_sec` from the completed unsolvable benchmark detailed CSV in `results/`. If there is exactly one matching file, the notebook selects it automatically; otherwise set `CSV_FILE` to the desired timestamped filename. Both benchmark notebooks can be run from the repository root or the `figures/` directory. The remaining notebooks generate the illustrative diagrams; run these with working directory `figures/`.

## Reproducibility and versioning

Use the Git revision or release tag together with the experiment metadata to identify the exact code used for each run. Historical experiments may have used earlier versions of the solvers; in particular, moving joint-loop detection after bypassing and pruning can change runtime and loop-detection statistics. Use the matching source revision for historical runs, or run a new evaluation with the current release. Keep raw results and manifests with the corresponding source version.

## Citation and licensing

Please cite the accompanying paper and the original baseline and benchmark publications. The original project LICENSE and baseline attribution headers are retained. Consult the baseline attribution headers and upstream license terms before redistributing baseline implementations or benchmark data. The ODrM* source header notes that the upstream repository lacks an explicit license; this release does not establish permission to redistribute that code.
