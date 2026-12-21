"""Article-clustered percentile intervals from paired WikiText line statistics."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(path):
    rows = defaultdict(list)
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows[row["model"]].append(row)
    clusters = np.array([int(r["cluster"]) for r in rows["base"]])
    assert len(clusters) == 256
    ix, group = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(20261221)
    # Each bootstrap replicate samples whole articles with replacement.
    mult = rng.multinomial(len(ix), [1 / len(ix)] * len(ix), size=5000)
    reps = np.vstack((np.ones(len(ix), dtype=int), mult))[:, group]

    def pool(key):
        model = rows[key]
        assert [int(r["cluster"]) for r in model] == clusters.tolist()
        x = np.array([[float(r[k]) for k in ["kept", "correct", "nll"]] for r in model])
        return reps @ x

    base = pool("base")
    den = reps.sum(1)

    def metrics(name):
        k, c, n = pool(name).T
        return np.stack((100 * k / base[:, 0], 100 * c / (16 * den), np.exp(n / den)))

    report = []
    for criterion, a, b in [
        ("controlled", "w00_168", "w01_168"),
        ("primary", "w00_167", "w01_338"),
    ]:
        pa, pb = metrics(a), metrics(b)
        for j, key in enumerate(["retention", "accuracy", "ppl"]):
            d = pb[j] - pa[j]
            lo, hi = np.quantile(d[1:], [0.025, 0.975])
            report.append(
                {
                    "criterion": criterion,
                    "articles": len(ix),
                    "metric": key,
                    "base": metrics("base")[j, 0],
                    "off": pa[j, 0],
                    "on": pb[j, 0],
                    "diff": d[0],
                    "lo": lo,
                    "hi": hi,
                }
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("reference") / "wikilines.csv",
    )
    args = p.parse_args()
    for r in summarize(args.path):
        print(
            r["criterion"],
            r["articles"],
            r["metric"],
            " ".join(f"{r[k]:.4f}" for k in ("base", "off", "on", "diff", "lo", "hi")),
        )
