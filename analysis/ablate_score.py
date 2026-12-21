"""Ablate the cost factors without a new forward pass (Python standard library).

Read the 28 candidate groups per development/guard draw from group_scores.csv.
The model refits on *sorted* column IDs. Equal selected sets imply the same
refit, including all subsequent scale choices for that draw. Different sets
require a new refit. Rankings alone cannot predict their downstream metrics.
"""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


def select(rows, cost, budget):
    benefit = [float(r["G"]) - float(r["F"]) for r in rows]
    if cost is None:
        scores = benefit
    else:
        median = statistics.median(cost)
        scores = [b / (1 + c / median) for b, c in zip(benefit, cost)]
    ranking = sorted((j for j, b in enumerate(benefit) if b > 0), key=lambda j: (-scores[j], j))
    return tuple(ranking[:budget])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv_path", nargs="?", type=Path, default=Path("results/group_scores.csv"))
    p.add_argument("--budget", type=int, default=4, choices=range(1, 29))
    args = p.parse_args()
    draws = defaultdict(list)
    with args.csv_path.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            draws[int(row["seed"])].append(row)
    if not draws:
        raise ValueError("Empty group score file")
    print("draw    no cost      perimeter    log rank     product      P=none R=product")
    for seed, rows in sorted(draws.items()):
        rows.sort(key=lambda r: int(r["group"]))
        if [int(r["group"]) for r in rows] != list(range(28)):
            raise ValueError(f"Unexpected group IDs in draw {seed}")
        half = [float(r["half"]) for r in rows]
        logr = [math.log2(max(2.0, float(r["r"]))) for r in rows]
        # Use the recorded float32 product after checking it against float64.
        full = [float(r["cost"]) for r in rows]
        if not all(math.isclose(p * q, c, rel_tol=1e-6) for p, q, c in zip(half, logr, full)):
            raise ValueError("Recorded and reconstructed scores disagree")
        ranks = [select(rows, cost, args.budget) for cost in (None, half, logr, full)]
        plain, perimeter, rank, product = map(set, ranks)
        if args.budget == 4:
            for selected, flag in ((plain, "off"), (product, "on")):
                if selected != {i for i, row in enumerate(rows) if int(row[flag])}:
                    raise ValueError(f"Selection mismatch in draw {seed}, {flag}")
        txt = [" ".join(map(str, ids)).ljust(12) for ids in ranks]
        print(f"{seed:<7}", *txt, f"{plain == perimeter!s:<6}", rank == product)


if __name__ == "__main__":
    main()
