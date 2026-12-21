"""Post hoc robustness audit of protection weights, based on v1.1 token predictions.

The supplementary outcomes were explored after the main 84 comparisons. The larger
Holm family here covers all 84 earlier and all 180 supplementary comparisons.
"""

import argparse
import json
from pathlib import Path

from compare import (
    CONTRASTS,
    DOMAINS,
    SIZES,
    Student,
    intervals,
    np,
    write,
)
from compare import analyze as compare

tests = CONTRASTS[:3]
arms = tuple(dict.fromkeys(x for _, a, b in tests for x in (a, b)))


def cluster_totals(root):
    out = {"arms": np.array(arms)}
    for size in SIZES:
        p = root / size
        cases = {
            r["arm"]: r
            for r in json.loads((p / "cases.json").read_text())
            if r["group"] == "fixed"
        }
        ids = np.array([cases[arm]["fit"] for arm in arms])
        out[size + "_t"] = np.array([cases[arm]["t"] for arm in arms])
        out[size + "_train"] = np.array([cases[arm]["train"] for arm in arms])
        assert np.ptp(out[size + "_t"]) == 0
        for dom in DOMAINS:
            with np.load(p / (dom + ".npz")) as f:
                loss = f["nll"][ids].astype(float)
                key = np.repeat(f["idx"], 16)
                y = f["y"]
            with np.load(p / ("base_" + dom + ".npz")) as f:
                base = f["nll"][0].astype(float)
                K = len(base)
                assert np.array_equal(f["y"], y[:K])
                assert np.array_equal(np.repeat(f["idx"], 16), key[:K])
                correct = f["top"][0] == f["y"]
            delta = loss[:, :K] - base
            for group, mask in (
                ("baseline_all", np.ones(K, dtype=bool)),
                ("baseline_correct", correct),
                ("baseline_incorrect", ~correct),
                ("outside_baseline", None),
            ):
                if mask is not None:
                    ix = key[:K][mask]
                    d = delta[:, mask]
                    metrics = {
                        "change_nll": d,
                        "damage": d.clip(0.0),
                        "abs_change": np.abs(d),
                    }
                else:
                    ix = key[K:]
                    metrics = {"nll": loss[:, K:]}
                pref = f"{size}_{dom}_{group}"
                inv = np.unique(ix, return_inverse=True)[1]
                out[pref + "_den"] = np.bincount(inv)
                for metric, values in metrics.items():
                    out[pref + "_" + metric] = np.stack(
                        [np.bincount(inv, weights=v) for v in values]
                    )
    return out


def analyze(root, output):
    previous = compare(root, output)
    d = cluster_totals(root)
    assert tuple(d["arms"]) == arms
    rows = []
    for size in SIZES:
        for dom in DOMAINS:
            for group in (
                "baseline_all",
                "baseline_correct",
                "baseline_incorrect",
                "outside_baseline",
            ):
                pref = f"{size}_{dom}_{group}"
                den = d[pref + "_den"]
                N, G = den.sum(), len(den)
                nums = []
                for metric in (
                    ["nll"]
                    if group == "outside_baseline"
                    else ["change_nll", "damage", "abs_change"]
                ):
                    num = d[pref + "_" + metric]
                    for _, a, b in tests:
                        i, j = arms.index(a), arms.index(b)
                        change = num[j] - num[i]
                        theta = change.sum() / N
                        se = np.linalg.norm((change - theta * den) / N) * np.sqrt(
                            G / (G - 1)
                        )
                        valid = se > 1e-16 and np.count_nonzero(change) >= 10
                        p = 2 * Student.sf(abs(theta) / se, G - 1) if valid else ""
                        nums.append(change)
                        drop1 = (change.sum() - change) / (N - den)
                        rows.append(
                            {
                                "size": size,
                                "corpus": dom,
                                "metric": metric,
                                "subset": group,
                                "left": a,
                                "right": b,
                                "train_left": d[size + "_train"][i],
                                "train_right": d[size + "_train"][j],
                                "t": d[size + "_t"][i],
                                "n_clusters": G,
                                "n_tokens": N,
                                "left_value": num[i].sum() / N,
                                "right_value": num[j].sum() / N,
                                "delta": theta,
                                "se": se,
                                "p_t": p,
                                "clusters_lower_right": int(np.sum(change < 0)),
                                "clusters_tied": int(np.sum(change == 0)),
                                "drop1_min": drop1.min(),
                                "drop1_max": drop1.max(),
                            }
                        )
                ci = intervals(np.stack(nums), den)
                for r, (lo, hi) in zip(rows[-len(ci) :], ci):
                    r.update(ci95_low=lo, ci95_high=hi)
    M = len(previous) + len(rows)
    assert M == 264
    tests_all = previous + rows
    pv = [float(r["p_t"] or 1.0) for r in tests_all]
    ix = np.argsort(pv)
    adj = np.minimum(1.0, np.maximum.accumulate(np.array(pv)[ix] * np.arange(M, 0, -1)))
    for q, j in zip(adj, ix):
        r = tests_all[j]
        r["p_holm_extended"] = q if r["p_t"] != "" else ""
        r["extended_family_size"] = M
    write(output / "diagnostic.csv", rows)
    write(
        output / "extended_holm.csv",
        [
            {
                col: r.get(
                    col, "equal_cell_mean" if col in ("size", "corpus") else "main"
                )
                for col in (
                    "size",
                    "corpus",
                    "metric",
                    "subset",
                    "left",
                    "right",
                    "delta",
                    "p_t",
                    "p_holm_extended",
                    "extended_family_size",
                )
            }
            for r in tests_all
        ],
    )
    for r in rows:
        if (
            r["metric"] == "damage"
            and r["subset"] == "baseline_all"
            and r["left"] == "guard_rank"
            and r["p_t"] != ""
        ):
            print(
                r["size"],
                r["corpus"],
                "damage {:.7f} to {:.7f}, delta {:.7f} [{:.7f}, {:.7f}] extended Holm={:.5g}".format(
                    r["left_value"],
                    r["right_value"],
                    r["delta"],
                    r["ci95_low"],
                    r["ci95_high"],
                    r["p_holm_extended"],
                ),
            )


if __name__ == "__main__":
    ag = argparse.ArgumentParser(description=__doc__)
    ag.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Root containing 2B, 4B and 9B scale runs",
    )
    ag.add_argument(
        "--out", type=Path, help="CSV output directory (default: RUN/audit)"
    )
    args = ag.parse_args()
    output = args.out or args.run / "audit"
    if output.resolve() == (Path(__file__).resolve().parent / "reference"):
        ag.error("Choose an output directory separate from the reference tables")
    output.mkdir(parents=True, exist_ok=True)
    analyze(args.run, output)
