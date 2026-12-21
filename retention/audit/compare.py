"""Aggregate the fixed fits in the 2B, 4B and 9B experiments.

Use diagnostic.py to run this analysis and the extended Holm adjustment.
"""

import os

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"
import csv
import json

import numpy as np
from scipy.stats import t as Student

SIZES = ("2B", "4B", "9B")
DOMAINS = ("wiki", "news")
# All 3 comparisons, for each use of geometry. Positive retention or negative NLL favors right.
CONTRASTS = (
    ("protection", "guard_rank", "guard_atg"),
    ("protection", "guard", "guard_geom"),
    ("protection", "guard", "guard_atg"),
    ("selection", "rank", "atg"),
    ("selection", "no", "geom"),
    ("selection", "no", "atg"),
)
ARMS = tuple(dict.fromkeys(x for _, a, b in CONTRASTS for x in (a, b)))


def write(out, rows):
    with open(out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cluster_totals(root):
    """Store clustered totals, not text, token IDs, or model weights."""
    d = {}
    saw = {}
    for size in SIZES:
        folder = root / size

        def read(name, folder=folder):
            with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
                return dict(f)

        cases = {
            c["arm"]: c
            for c in json.loads((folder / "cases.json").read_text())
            if c["group"] == "fixed"
        }
        assert set(cases) == set(ARMS)
        fit = np.array([cases[a]["fit"] for a in ARMS])
        d[size + "_fit"] = fit
        d[size + "_t"] = np.array([cases[a]["t"] for a in ARMS])
        d[size + "_norm"] = (
            float(json.loads((folder / "groups.json").read_text())["norm"])
            * d[size + "_t"]
        )
        for split, n in [("train", 512), ("dev", 192), ("sst", 872)]:
            src = read(split)
            assert src["em5"].shape[1] == n
            if split == "sst":
                assert np.array_equal(
                    src["em5"], (src["chosen"] == src["y"].reshape(-1, 7)[:, :5]).all(2)
                )
            scores = src["em5"][fit].sum(1)
            if split != "sst":
                assert np.array_equal(scores, [cases[a][split] for a in ARMS])
            d[size + "_" + split] = scores
        for dom in DOMAINS:
            x, base = read(dom), read("base_" + dom)
            m, n = len(base["idx"]), len(x["idx"])
            assert len(x["y"]) == n * 16 and len(base["y"]) == 16 * m
            assert np.array_equal(base["y"], x["y"][: 16 * m]) and np.array_equal(
                base["idx"], x["idx"][:m]
            )
            if dom in saw:
                assert np.array_equal(x["idx"], saw[dom][0][:n])
                assert np.array_equal(x["y"], saw[dom][1][: 16 * n])
            saw[dom] = (x["idx"], x["y"])
            eligible = base["top"][0] == base["y"]
            kept = eligible[None, :] & (x["top"][fit, : 16 * m] == base["y"][None, :])
            denom = eligible.reshape(m, 16).sum(1)
            for met, k, num, den in (
                (
                    "nll",
                    n,
                    x["nll"][fit].astype(float).reshape(len(ARMS), n, 16).sum(-1),
                    np.full(n, 16),
                ),
                ("R_pp", m, kept.reshape(len(ARMS), m, 16).sum(-1), denom),
            ):
                key = f"{size}_{dom}_{met}"
                ids, ix = np.unique(x["idx"][:k], return_inverse=True)
                assert len(ids) == k if dom == "news" else len(ids) < k
                d[key + "_ids"] = ids
                d[key + "_den"] = np.bincount(ix, weights=den)
                d[key + "_num"] = np.stack(
                    [np.bincount(ix, weights=row) for row in num]
                )
                assert np.allclose(d[key + "_num"].sum(1), num.sum(1))
    d["arms"] = np.array(ARMS)
    return d


def intervals(num, den):
    # Original paired article/row percentile interval. Same draws as scale/code/analysis.py.
    rng = np.random.default_rng(22528)
    g = len(den)
    res = []
    for _ in range(50):
        ix = rng.integers(g, size=(200, g))
        hits = np.bincount(
            (ix + np.arange(200)[:, None] * g).ravel(), minlength=ix.size
        ).reshape(ix.shape)
        res.append((hits @ num.T) / (hits @ den)[:, None])
    return np.quantile(np.vstack(res), [0.025, 0.975], axis=0).T


def analyze(root, output):
    d = cluster_totals(root)
    assert tuple(d["arms"]) == ARMS
    rows = []
    grouped = {}
    i, j = np.array([[ARMS.index(a), ARMS.index(b)] for _, a, b in CONTRASTS]).T
    for size in SIZES:
        for dom in DOMAINS:
            for met, factor in (("nll", 1.0), ("R_pp", 100.0)):
                k = f"{size}_{dom}_{met}"
                ids, den, num = [d[k + "_" + x] for x in ("ids", "den", "num")]
                N = den.sum()
                G = len(ids)
                deltas = factor * (num[j] - num[i])
                theta = deltas.sum(1) / N
                ci = intervals(deltas, den)
                score = (deltas - theta[:, None] * den) * np.sqrt(G / (G - 1)) / N
                loo = (deltas.sum(1)[:, None] - deltas) / (N - den)
                for t, (use, a, b) in enumerate(CONTRASTS):
                    left, right = i[t], j[t]

                    def marks(label, size=size, left=left, right=right):
                        return d[size + "_" + label][[left, right]]

                    assert np.diff(marks("t"))[0] == 0
                    tm0, tm1 = marks("train")
                    dp0, dp1 = marks("dev")
                    ts0, ts1 = marks("sst")
                    fit0, fit1 = marks("fit")
                    row = {
                        "size": size,
                        "corpus": dom,
                        "metric": met,
                        "method": use,
                        "left": a,
                        "right": b,
                        "t": marks("t")[0],
                        "update_norm": marks("norm")[0],
                        "left_train": tm0,
                        "right_train": tm1,
                        "left_dev": dp0,
                        "right_dev": dp1,
                        "left_sst": ts0,
                        "right_sst": ts1,
                        "same_fit": int(fit0 == fit1),
                        "equal_train": int(tm0 == tm1),
                        "n_clusters": G,
                        "denominator": int(N),
                        "clusters_with_net_change": np.count_nonzero(deltas[t]),
                        "left_value": factor * num[left].sum() / N,
                        "right_value": factor * num[right].sum() / N,
                        "delta": theta[t],
                        "ci95_low": ci[t, 0],
                        "ci95_high": ci[t, 1],
                        "drop1_min": loo[t].min(),
                        "drop1_max": loo[t].max(),
                        "net_kept": int((num[right] - num[left]).sum())
                        if met == "R_pp"
                        else "",
                    }
                    if fit0 == fit1:
                        assert (deltas[t] == 0).all()
                    rows.append(row)
                    grouped.setdefault((met, use, a, b), []).append(
                        (row, dict(zip([(dom, int(z)) for z in ids], score[t])))
                    )
                    row["se"] = np.linalg.norm(score[t])
                    row["df"] = G - 1
    summary = []
    for (met, use, a, b), cells in grouped.items():
        assert len(cells) == 6
        effects = np.array([x["delta"] for x, _ in cells])
        shared = {}
        for row, score in cells:
            for key, v in score.items():
                shared[key] = shared.get(key, 0.0) + v / len(cells)
        lof = [effects[[r["size"] != size for r, _ in cells]].mean() for size in SIZES]
        summary.append(
            {
                "metric": met,
                "method": use,
                "left": a,
                "right": b,
                "delta": effects.mean(),
                "favor_right": int(
                    np.sum(effects < 0 if met == "nll" else effects > 0)
                ),
                "tied": int(np.sum(effects == 0)),
                "cells_with_equal_train": sum(r["equal_train"] for r, _ in cells),
                "cells_with_same_fit": sum(r["same_fit"] for r, _ in cells),
                "drop_size_min": min(lof),
                "drop_size_max": max(lof),
                "se": np.linalg.norm(list(shared.values())),
                "df": min(r["df"] for r, _ in cells),
            }
        )
    # One broad post-hoc family. Dispersion between independently retrained models is NOT estimated.
    allrows = rows + summary
    M = len(allrows)
    assert M == 84
    p = []
    for r in allrows:
        theta, se, df = r["delta"], r["se"], r["df"]
        valid = se > 1e-16 and r.get("clusters_with_net_change", 100) >= 10
        if valid:
            raw = 2 * Student.sf(abs(theta) / se, df)
            half = se * Student.ppf(1 - 0.05 / (2 * M), df)
            h95 = se * Student.ppf(0.975, df)
            r.update(
                t_95_low=theta - h95,
                t_95_high=theta + h95,
                bonf_95_low=theta - half,
                bonf_95_high=theta + half,
                p_t=raw,
            )
        else:
            raw = 1.0
            r.update(t_95_low="", t_95_high="", bonf_95_low="", bonf_95_high="", p_t="")
        p.append(raw)
    order = np.argsort(p)
    adjusted = np.minimum(
        1.0, np.maximum.accumulate(np.array(p)[order] * np.arange(M, 0, -1))
    )
    for q, jj in zip(adjusted, order):
        row = allrows[jj]
        row["p_holm"] = q if row["p_t"] != "" else ""
        row["family_size"] = M
    write(output / "cell_deltas.csv", rows)
    write(output / "equal_weight.csv", summary)
    return allrows
