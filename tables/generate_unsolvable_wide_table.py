#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

ALGORITHM_ORDER = ["CBS*", "LaCAM", "LaCAM*", "EPEA*", "ODrM*"]
CLASS_LABELS = {
    "corridor_swap": "Corridor swaps",
    "corridor_order_reversal": "Corridor order reversals",
    "fully_occupied_permutation": "Fully occupied permutations",
    "star_leaf_permutation": "Star leaf permutations",
}


def sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def fmt_runtime(mean: float, std: float) -> str:
    return f"{mean:.4f}~$\\pm$~{std:.4f}"


def fmt_expansions(mean: float, std: float) -> str:
    return f"{mean:,.0f}~$\\pm$~{std:,.0f}"


def display_class(raw: str) -> str:
    return CLASS_LABELS.get(raw, raw.replace("_", " ").title())


def build_table(rows: list[dict[str, str]]) -> str:
    classes = sorted({row["unsolvable_class"] for row in rows})
    present = {row["algorithm"] for row in rows}
    algorithms = [a for a in ALGORITHM_ORDER if a in present]
    algorithms += sorted(present - set(algorithms))

    groups: dict[tuple[str, int, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["unsolvable_class"], int(row["k"]), row["algorithm"])].append(row)

    stats = {}
    repetition_counts = set()
    for key, group in groups.items():
        runtimes = [float(row["runtime_sec"]) for row in group]
        expansions = [float(row["total_expansions"]) for row in group]
        repetition_counts.add(len(group))
        stats[key] = {
            "runtime_mean": statistics.mean(runtimes),
            "runtime_std": sample_std(runtimes),
            "exp_mean": statistics.mean(expansions),
            "exp_std": sample_std(expansions),
            "proved": sum(row["status"] == "no_solution" for row in group),
            "n": len(group),
        }

    if len(repetition_counts) != 1:
        raise ValueError(f"Unequal repetition counts: {sorted(repetition_counts)}")
    repetitions = next(iter(repetition_counts))

    lines = [
        r"% Required packages: \\usepackage{booktabs,multirow,graphicx}",
        r"% Standard deviations use the sample definition (n-1).",
        r"\\begin{table*}[t]",
        r"\\centering",
        (
            r"\\caption{Results on unsolvable MAPF instances. Runtime is measured in seconds, "
            r"and expansions denotes \\texttt{total\\_expansions} as reported by each implementation. "
            rf"Values are mean $\\pm$ standard deviation over {repetitions} randomly generated "
            r"instances. Proved is the number of runs that returned \\texttt{no\\_solution}; "
            r"all remaining runs timed out at 30 seconds. Runtime and expansion averages include "
            r"timed-out runs, using the values recorded at termination.}"
        ),
        r"\\label{tab:unsolvable_results}",
        r"\\setlength{\\tabcolsep}{2.5pt}",
        r"\\resizebox{\\textwidth}{!}{%",
        "\\\\begin{tabular}{ll" + "rrr" * len(algorithms) + "}",
        r"\\toprule",
        r"\\multirow{2}{*}{Instance class} &",
        r"\\multirow{2}{*}{$k$} &",
    ]

    for i, algorithm in enumerate(algorithms):
        lines.append(
            f"\\\\multicolumn{{3}}{{c}}{{{algorithm}}}"
            + (r" \\\\" if i == len(algorithms) - 1 else " &")
        )

    lines.append(
        " ".join(
            f"\\\\cmidrule(lr){{{3 + 3*i}-{5 + 3*i}}}"
            for i in range(len(algorithms))
        )
    )
    lines.append(
        "& & "
        + " & ".join(
            header
            for _ in algorithms
            for header in ("Runtime", "Expansions", "Proved")
        )
        + r" \\\\"
    )
    lines.append(r"\\midrule")

    for class_index, class_name in enumerate(classes):
        ks = sorted({int(row["k"]) for row in rows if row["unsolvable_class"] == class_name})
        if class_index:
            lines.append(r"\\midrule")

        for k_index, k in enumerate(ks):
            class_cell = (
                f"\\\\multirow{{{len(ks)}}}{{*}}{{{display_class(class_name)}}}"
                if k_index == 0 else ""
            )
            cells = [class_cell, str(k)]
            for algorithm in algorithms:
                result = stats[(class_name, k, algorithm)]
                cells.extend([
                    fmt_runtime(result["runtime_mean"], result["runtime_std"]),
                    fmt_expansions(result["exp_mean"], result["exp_std"]),
                    f'{result["proved"]}/{result["n"]}',
                ])
            lines.append(" & ".join(cells) + r" \\\\"
            )

    lines.extend([
        r"\\bottomrule",
        r"\\end{tabular}%",
        r"}",
        r"\\end{table*}",
    ])
    # The strings above are double-escaped for safe shell embedding.
    return "\n".join(lines).replace("\\\\", "\\")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("unsolvable_results.tex"))
    args = parser.parse_args()

    with args.csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("CSV contains no rows")

    args.output.write_text(build_table(rows) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
