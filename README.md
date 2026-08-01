# CBS*: Complete Conflict-Based Search for Multi-Agent Path Finding

This archive contains the implementation and experimental code accompanying the anonymous submission **“Complete Conflict-Based Search for Multi-Agent Path Finding.”**

CBS* extends Conflict-Based Search (CBS) with detection of repeated nonterminal joint configurations and permanent meta-agent merging. The archive also contains the baseline implementations and scripts used for the solvable MovingAI experiments and the six-class unsolvable benchmark.

## Contents

A typical archive layout is:

```text
.
├── cbs_star_optimized.py       # CBS* implementation used in the experiments
├── cbs_star_basic.py           # Simpler reference implementation of CBS*
├── cbs_optimized.py            # Optimized CBS baseline
├── mapf_algos/
│   ├── lacam.py                # LaCAM and LaCAM*
│   ├── epea_star.py            # EPEA*
│   └── odrm_star.py            # ODrM*
├── movingai_benchmark.py       # Solvable MovingAI benchmark
├── unsolvable_benchmark.py     # Six-class unsolvable benchmark
├── plot_movingai_results.py    # Solvable-result plotting script
├── data/                       # Generated instances and benchmark data
├── results/                    # Detailed and aggregated CSV results
└── figures/                    # Generated figures
```

The optimized CBS and CBS* implementations are the versions used for the reported experiments. The basic implementations are included as more direct reference versions.

## Requirements

- Python 3.10 or newer is recommended.
- The core solvers and benchmark scripts use the Python standard library.
- Figure generation requires Matplotlib.

Install the plotting dependency with:

```bash
python -m pip install matplotlib
```

Run all commands from the root directory of the extracted archive so that the local solver modules can be imported correctly.

## Quick sanity check

A small unsolvable-benchmark run can be used to verify the installation:

```bash
python unsolvable_benchmark.py --k_min 5 --k_max 5 --reps 1 --time_limit 5 --algorithms "CBS*" "ODrM*" --no_timestamp
```

The script should generate the selected instances, run the requested algorithms, print one result line per run, and write JSON/CSV files under `data/` and `results/`.

Algorithm names containing `*` should be quoted in shells that treat `*` as a wildcard.

## Using CBS* directly

The solver accepts an adjacency-list graph and dictionaries mapping agent identifiers to start and goal vertices:

```python
from cbs_star_optimized import CBSStar

graph = {
    "L": ["u"],
    "u": ["L", "v"],
    "v": ["u", "R"],
    "R": ["v"],
}

starts = {
    1: "u",
    2: "v",
}

goals = {
    1: "v",
    2: "u",
}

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

The principal objective used in the experiments is `sum_of_loss`. The implementation also contains support for the additional objectives described in the supplementary material.

## Reproducing the unsolvable benchmark

The unsolvable benchmark uses six structurally distinct classes on 10-by-10 grids. The exact class identifiers are listed in `UNSOLVABLE_CLASSES` near the top of `unsolvable_benchmark.py`.

The reported configuration uses:

- agent counts \(k = 5, 10, \ldots, 40\);
- five repetitions per class and agent count;
- a 30-second wall-clock limit;
- the sum-of-loss objective;
- fixed seed 0.

Run the complete configuration with:

```bash
python unsolvable_benchmark.py --width 10 --height 10 --k_min 5 --k_max 40 --k_step 5 --reps 5 --time_limit 30 --algorithms "CBS*" "LaCAM*" "EPEA*" "ODrM*"
```

To generate and save the instances without running the algorithms:

```bash
python unsolvable_benchmark.py --k_min 5 --k_max 40 --k_step 5 --reps 5 --generate_only
```

Useful options include:

```text
--algorithms              Algorithms to run
--k_min, --k_max          Agent-count range
--k_step                  Difference between consecutive agent counts
--reps                    Repetitions per class and agent count
--time_limit              Wall-clock limit per run in seconds
--instances_out           Output JSON containing generated instances
--detailed_results_out    Per-instance and per-algorithm CSV
--summary_results_out     Aggregated CSV
--no_timestamp            Do not append a timestamp to result filenames
```

The instance generator and randomized solvers use fixed seeds to make the benchmark reproducible.

## Reproducing the MovingAI benchmark

`movingai_benchmark.py` is intentionally self-running. It does not require command-line arguments. Edit the configuration constants and the `CONFIG` dictionary near the top of the file, then run:

```bash
python movingai_benchmark.py
```

The script supports official MovingAI `.map` and `.scen` files and can automatically download the required official archives when they are missing.

For the expanded supplementary evaluation, use the following maps:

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
```

Use all 25 random scenarios and the common agent-count range:

```python
SCENARIO_NUMBERS = list(range(1, 26))

CONFIG["maps"] = BENCHMARK_MAPS.copy()
CONFIG["agent_counts"] = list(range(5, 41, 5))
CONFIG["scenario_set"] = "random"
CONFIG["scenario_numbers"] = SCENARIO_NUMBERS.copy()
CONFIG["algorithms"] = [
    "CBS",
    "CBS*",
    "LaCAM",
    "LaCAM*",
    "EPEA*",
    "ODrM*",
]
CONFIG["time_limit"] = 30.0
CONFIG["seed"] = 0
CONFIG["download_if_missing"] = True
CONFIG["dry_run"] = False
```

Each benchmark instance uses the first \(k\) start-goal pairs in the selected scenario file.

To verify the data and enumerate the instances without running the algorithms, set:

```python
CONFIG["dry_run"] = True
```

The MovingAI script writes:

- an instance/metadata JSON file;
- a detailed per-run CSV file;
- an aggregated summary CSV file.

Unless `CONFIG["no_timestamp"]` is set to `True`, timestamps are appended to the output filenames.

## Reproducing the solvable-result figures

The detailed CSV produced by `movingai_benchmark.py` is the input to `plot_movingai_results.py`.

Before running the plotting script, set its paths near the top of the file:

```python
CSV_PATH = Path("results/movingai_detailed_<timestamp>.csv")
FIGURES_DIR = Path("figures")
```

Then run:

```bash
python plot_movingai_results.py
```

The script generates the completion-rate and mean-runtime figures. In the runtime aggregation, unsuccessful and timed-out runs contribute the full 30-second cutoff. A LaCAM* run with status `solution_t` returned an incumbent only when the time limit was reached; it is therefore treated as incomplete and contributes the cutoff runtime.

The plotting script may also generate an auxiliary LaCAM solution-cost-gap figure. This figure is not required to reproduce the figures included in the supplementary material.

For PDF figures intended for the paper, Matplotlib should embed TrueType fonts rather than Type 3 fonts:

```python
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
```

## Result fields and status values

The detailed CSV files contain common fields such as:

```text
instance_id
algorithm
status
solved
runtime_sec
time_limit_sec
final_cost
optimal
total_expansions
```

CBS* additionally reports statistics including:

```text
merges
merge_sizes
max_meta_agent_size
ct_expansions
low_level_calls
low_level_expansions
loop_detection_calls
loop_detection_time_sec
merge_low_level_expansions
```

Important status values include:

- `solution`: the run completed and returned a solution;
- `solution_t`: LaCAM* returned an incumbent at the time limit;
- `timeout`: the run reached the wall-clock limit without a completed result;
- `no_solution`: the algorithm established infeasibility;
- `error`: the run terminated with an exception, recorded in the `error` field.

The `optimal` field should be used when deciding whether a returned solution is a proved optimal reference. In particular, a `solution_t` incumbent is not treated as a proved optimum.

## Reproducibility notes

- All algorithms receive the same graph, starts, goals, objective, and wall-clock limit for a given instance.
- CBS, CBS*, EPEA*, and ODrM* are deterministic under fixed inputs and tie-breaking.
- LaCAM and LaCAM* receive deterministic per-instance seeds.
- Runtime values depend on the machine and operating system. The reported experiments were run sequentially on the hardware described in the supplementary material.
- The full benchmark is computationally expensive. A small sanity check is recommended before starting the complete run.

## Baseline implementations

The baseline modules are adaptations of the original or official implementations of LaCAM/LaCAM*, EPEA*, and ODrM*. They were modified to provide:

- a common adjacency-list graph interface;
- a common solution representation;
- the sum-of-loss objective used in the experiments;
- a shared wall-clock timeout;
- reproducible random seeds where applicable;
- detailed benchmark statistics.

The supplementary material describes the provenance and algorithm-specific adaptations in more detail.

## Anonymity

This archive is intended for anonymous peer review. It does not contain author-identifying information or links to a non-anonymous project repository.

## Troubleshooting

### `ModuleNotFoundError`

Run the benchmark from the archive root:

```bash
cd /path/to/extracted/archive
python movingai_benchmark.py
```

Do not run a benchmark script from inside `mapf_algos/`.

### MovingAI files are not found

Leave:

```python
CONFIG["download_if_missing"] = True
```

or set `CONFIG["benchmark_dir"]` to an existing directory containing the official `.map` and `.scen` files.

### A full run takes too long

First reduce the configuration, for example:

```python
CONFIG["maps"] = ["random-32-32-10"]
CONFIG["agent_counts"] = [5]
CONFIG["scenario_numbers"] = [1]
CONFIG["algorithms"] = ["CBS*"]
CONFIG["time_limit"] = 5.0
```

After confirming that the output is correct, restore the reported configuration.

### Output files are overwritten

By default, the benchmark scripts append timestamps. Use `--no_timestamp` for the unsolvable benchmark or set `CONFIG["no_timestamp"] = True` for the MovingAI benchmark only when exact output paths are desired.
