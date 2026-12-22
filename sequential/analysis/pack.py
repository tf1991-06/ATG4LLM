"""Optional export from nine scored, paired NPZs. Only correctness bits leave the archive."""
import argparse
import csv
import sys
from pathlib import Path


from reproduce import DRAWS, METHODS, ORDERS, SHAPES
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path, help="directory of scored per-route NPZs")
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["order", "draw", "method", "metric", "bits_hex"])
    for order in ORDERS:
        for draw in range(DRAWS):
            with np.load(args.paired / f"d{draw}_{order}.npz", allow_pickle=False) as z:
                if z["methods"].item() != METHODS:
                    raise ValueError("unexpected method order")
                for metric, shape in SHAPES.items():
                    scores = z[metric]
                    if scores.shape != (len(METHODS), *shape) or scores.dtype != np.bool_:
                        raise ValueError(f"invalid {metric}")
                    for method, row in zip(METHODS, scores):
                        out.writerow([order, draw, method, metric,
                                      np.packbits(row, bitorder="big").tobytes().hex()])


if __name__ == "__main__":
    main()
