from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

csv_path = Path(r"/mnt/data/unsolvable_benchmark_detailed_20260725_191628.csv")
png_path = Path(r"/mnt/data/runtime_vs_agents_all_environments.png")
pdf_path = Path(r"/mnt/data/runtime_vs_agents_all_environments.pdf")

algorithm_order = ['CBS*', 'LaCAM*', 'EPEA*', 'ODrM*']
algorithm_colors = {'CBS*': 'tab:blue', 'LaCAM*': 'tab:orange', 'EPEA*': 'tab:green', 'ODrM*': 'tab:red'}
environment_order = ['corridor_swap', 'corridor_order_reversal', 'cycle_non_rotation', 'localized_cycle_unsat', 'cycle_leaf_direct_swap', 'star_leaf_permutation']
environment_titles = {'corridor_swap': 'Corridor swaps', 'corridor_order_reversal': 'Corridor order reversals', 'cycle_non_rotation': 'Cycle non-rotation', 'localized_cycle_unsat': 'Localized cycle', 'cycle_leaf_direct_swap': 'Cycle-leaf direct swaps', 'star_leaf_permutation': 'Star leaf permutations'}

with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
    rows = list(csv.DictReader(handle))

grouped = defaultdict(list)
for row in rows:
    environment = row["unsolvable_class"]
    algorithm = row["algorithm"]
    if environment in environment_order and algorithm in algorithm_order:
        grouped[(environment, algorithm, int(row["k"]))].append(
            float(row["runtime_sec"])
        )

agent_counts = sorted({key[2] for key in grouped})
summary = {}

for environment in environment_order:
    for algorithm in algorithm_order:
        for k in agent_counts:
            values = grouped[(environment, algorithm, k)]
            if not values:
                raise ValueError(
                    f"Missing runs for environment={environment}, "
                    f"algorithm={algorithm}, k={k}"
                )
            summary[(environment, algorithm, k)] = (
                statistics.mean(values),
                statistics.stdev(values) if len(values) > 1 else 0.0,
            )

fig, axes = plt.subplots(
    2,
    3,
    figsize=(13.5, 7.4),
    sharex=True,
    sharey=True,
)

for axis, environment in zip(axes.flat, environment_order):
    for algorithm in algorithm_order:
        means = [
            summary[(environment, algorithm, k)][0]
            for k in agent_counts
        ]
        standard_deviations = [
            summary[(environment, algorithm, k)][1]
            for k in agent_counts
        ]

        axis.errorbar(
            agent_counts,
            means,
            yerr=standard_deviations,
            label=algorithm,
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            capsize=2.5,
            color=algorithm_colors[algorithm],
        )

    axis.axhline(
        30.0,
        linestyle="--",
        linewidth=1.0,
        color="0.45",
        alpha=0.8,
    )
    axis.set_title(environment_titles[environment], fontsize=11)
    axis.set_yscale("log")
    axis.set_xticks(agent_counts)
    axis.grid(True, which="both", alpha=0.25)
    axis.tick_params(labelsize=9)

fig.supxlabel("Number of agents", fontsize=11, y=0.035)
fig.supylabel("Runtime (seconds, log scale)", fontsize=11)
fig.suptitle(
    "Runtime vs. number of agents across unsolvable MAPF environments",
    fontsize=13,
    y=0.995,
)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=4,
    frameon=True,
    bbox_to_anchor=(0.5, 0.955),
)

fig.tight_layout(rect=(0.03, 0.055, 1.0, 0.89))
fig.savefig(png_path, dpi=250, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
plt.show()
