# CBS*: Complete Conflict-Based Search for Multi-Agent Path Finding

This archive contains the implementation and experimental code accompanying the anonymous submission **“Complete Conflict-Based Search for Multi-Agent Path Finding.”**

CBS* extends Conflict-Based Search (CBS) with detection of repeated nonterminal joint configurations and permanent meta-agent merging. The archive also includes the baseline implementations, benchmark data, result files, and figure-generation notebooks used for the evaluation.

## Archive contents

```text
.
├── cbs_star_optimized.py       # CBS* implementation used in the experiments
├── cbs_star_basic.py           # Simpler reference implementation of CBS*
├── cbs_optimized.py            # Optimized CBS baseline used in experiments
├── cbs_basic.py                # Simpler reference implementation of CBS
├── cbs_star_with_heuristics.py # CBS* variant with high-level enhancements
├── cbs_with_heuristics.py      # CBS variant with high-level enhancements
├── mapf_algos/
│   ├── lacam.py                # LaCAM and LaCAM*
│   ├── epea_star.py            # EPEA* under sum of loss
│   ├── epea_star_sum_of_costs.py
│   └── odrm_star.py            # ODrM*
├── movingai_benchmark.py       # Solvable MovingAI benchmark
├── unsolvable_benchmark.py     # Six-class unsolvable benchmark
├── test_3by3_no_solution.py    # Small infeasibility example
├── data/
│   ├── movingai/               # Included MovingAI maps and scenarios
│   └── unsolvable_instances.json
├── results/                    # Detailed, summary, and instance files
└── figures/                    # Figure notebooks and generated PDFs
```

The optimized CBS and CBS* implementations are the versions used for the reported experiments. The basic implementations are included as clearer reference versions.

## Requirements

- Python 3.10 or newer.
- The solvers and benchmark scripts use only the Python standard library.
- Re-running the figure notebooks requires Jupyter and Matplotlib; `SwapInstance.ipynb` also uses NetworkX.

Optional plotting dependencies can be installed with:

```bash
python -m pip install jupyter matplotlib networkx
```

Run commands from the root directory of the extracted archive so that the local solver modules can be imported correctly.

## Quick sanity check

The following small run verifies instance generation and the CBS*/ODrM* adapters without overwriting the archived results:

```bash
python unsolvable_benchmark.py --k_min 5 --k_max 5 --reps 1 --time_limit 5 --algorithms "CBS*" "ODrM*" --instances_out results/sanity_instances.json --detailed_results_out results/sanity_detailed.csv --summary_results_out results/sanity_summary.csv --no_timestamp
```

The script runs all six unsolvable classes for `k=5`, prints one result line per algorithm and instance, and writes the three requested output files. Algorithm names containing `*` should be quoted in shells that expand wildcards.

## Using CBS* directly

```python
from cbs_star_optimized import CBSStar

graph = {
    "L": ["u"],
    "u": ["L", "v"],
    "v": ["u", "R"],
    "R": ["v"],
}
starts = {1: "u", 2: "v"}
goals = {1: "v", 2: "u"}

solver = CBSStar(
    graph=graph,
    starts=starts,
    goals=goals,
    objective="sum_of_loss",
    max_runtime_sec=30.0,
)
solution, info = solver.solve()

print("status:", info["status"])
print("solution:", solution)
print("merges:", info.get("merges"))
print("expansions:", info.get("total_expansions"))
```

The experiments use `sum_of_loss`. The optimized CBS* implementation also supports `makespan` and standard permanent-arrival `SOC`; the other benchmark adapters are invoked with `sum_of_loss` for consistent comparison.

## Reproducing the unsolvable benchmark

The six class identifiers are listed in `UNSOLVABLE_CLASSES` in `unsolvable_benchmark.py`. The reported configuration uses:

- 10-by-10 grids;
- agent counts `k = 5, 10, ..., 40`;
- five repetitions per class and agent count;
- a 30-second wall-clock limit;
- the sum-of-loss objective;
- fixed seed 0.

Run the reported configuration with:

```bash
python unsolvable_benchmark.py --width 10 --height 10 --k_min 5 --k_max 40 --k_step 5 --reps 5 --time_limit 30 --algorithms "CBS*" "LaCAM*" "EPEA*" "ODrM*"
```

Generate and save instances without running solvers with:

```bash
python unsolvable_benchmark.py --k_min 5 --k_max 40 --k_step 5 --reps 5 --generate_only
```

Important options are:

```text
--algorithms              Algorithms to run
--k_min, --k_max          Agent-count range
--k_step                  Difference between consecutive agent counts
--reps                    Repetitions per class and agent count
--time_limit              Wall-clock limit per run in seconds
--instances_out           Output JSON containing generated instances
--detailed_results_out    Per-instance and per-algorithm CSV
--summary_results_out     Aggregated CSV
--no_timestamp            Use the exact configured output filenames
```

## Reproducing the MovingAI benchmark

`movingai_benchmark.py` uses the `CONFIG` dictionary near the top of the file rather than command-line arguments. Edit that dictionary and run:

```bash
python movingai_benchmark.py
```

The archive already includes the official `.map` and random `.scen` files required by the reported configuration. The script can also download missing official archives when `CONFIG["download_if_missing"]` is true.

For the expanded supplementary evaluation, use:

```python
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

SCENARIO_NUMBERS = list(range(1, 26))

CONFIG["maps"] = BENCHMARK_MAPS.copy()
CONFIG["agent_counts"] = list(range(5, 41, 5))
CONFIG["scenario_set"] = "random"
CONFIG["scenario_numbers"] = SCENARIO_NUMBERS.copy()
CONFIG["algorithms"] = [
    "CBS", "CBS*", "LaCAM", "LaCAM*", "EPEA*", "ODrM*"
]
CONFIG["time_limit"] = 30.0
CONFIG["seed"] = 0
CONFIG["download_if_missing"] = True
CONFIG["dry_run"] = False
```

Each instance uses the first `k` start-goal pairs in the selected scenario file. Set `CONFIG["dry_run"] = True` to validate and enumerate the instances without running the algorithms.

The script writes:

- an instance/metadata JSON file;
- a detailed per-run CSV file;
- an aggregated summary CSV file.

Timestamps are appended unless `CONFIG["no_timestamp"]` is true. Saved paths are relative to the archive when possible, so generated metadata does not expose a local machine path.

## Reproducing the figures

Run the notebooks from the archive root or from the `figures/` directory. They use paths relative to the archive and the included result files.

- `figures/SolvableBenchmarksPlot.ipynb` regenerates `solvable_benchmark_results.pdf` for the three main solvable maps using scenarios 1–5.
- `figures/AdditionalMovingAIResults.ipynb` regenerates `movingai_completed_runs.pdf` and `movingai_mean_runtime.pdf` for the ten-map, 25-scenario evaluation.
- `figures/UnsolvableInstancesPlot.ipynb` regenerates `unsolvable_instances_results.pdf`.
- `figures/UnsolvableInstanceClasses.ipynb`, `SwapInstance.ipynb`, `CBSInfiniteLoopExample.ipynb`, and `TRDPCounterexample.ipynb` generate the explanatory figures.

Unsuccessful runs and runs that reach the cutoff contribute the full 30-second cutoff to the mean-runtime figures. A LaCAM* `solution_t` result contains an incumbent found by the cutoff, but the run is still treated as incomplete for completion-rate and runtime aggregation.

## Result fields and status values

Detailed CSV files include fields such as:

```text
instance_id, algorithm, status, solved, runtime_sec, time_limit_sec,
final_cost, optimal, total_expansions
```

CBS* also reports merge, high-level, low-level, and loop-detection statistics. Important statuses are:

- `solution`: a completed solution;
- `solution_t`: a LaCAM* incumbent returned at the time limit;
- `timeout`: no completed result before the wall-clock limit;
- `no_solution`: infeasibility was established;
- `error`: execution ended with an exception recorded in the `error` field.

Use the `optimal` field when selecting a proved optimal reference. A `solution_t` incumbent is not a proved optimum.

## Reproducibility notes

- All algorithms receive the same graph, starts, goals, sum-of-loss objective, and wall-clock limit for a given benchmark instance.
- CBS, CBS*, EPEA*, and ODrM* are deterministic under fixed inputs and tie-breaking.
- LaCAM and LaCAM* receive deterministic per-instance seeds.
- Runtime values depend on the machine and operating system; the reported hardware is described in the supplementary material.
- The full benchmark is computationally expensive. Run the sanity check before starting the complete evaluation.

## Baseline implementations

The LaCAM/LaCAM*, EPEA*, and ODrM* modules adapt original or official implementations to a common adjacency-list interface, common path representation, sum-of-loss objective, wall-clock timeout, reproducible randomization, and benchmark-statistics interface. The supplementary material describes their provenance and algorithm-specific adaptations.

## Anonymity

This review archive excludes version-control history, editor settings, bytecode caches, notebook checkpoints, author names, personal repository links, and absolute local paths. Restore the non-anonymous license and repository information only after anonymous review ends.

## Troubleshooting

### `ModuleNotFoundError`

Run commands from the archive root, not from inside `mapf_algos/`:

```bash
cd /path/to/extracted/archive
python movingai_benchmark.py
```

### MovingAI files are not found

Keep `CONFIG["download_if_missing"] = True`, or set `CONFIG["benchmark_dir"]` to a directory containing the official `.map` and `.scen` files.

### A full run takes too long

Start with:

```python
CONFIG["maps"] = ["random-32-32-10"]
CONFIG["agent_counts"] = [5]
CONFIG["scenario_numbers"] = [1]
CONFIG["algorithms"] = ["CBS*"]
CONFIG["time_limit"] = 5.0
```

### Output files are overwritten

The benchmark scripts append timestamps by default. Use `--no_timestamp` for the unsolvable benchmark or `CONFIG["no_timestamp"] = True` for MovingAI only when exact output paths are desired.
