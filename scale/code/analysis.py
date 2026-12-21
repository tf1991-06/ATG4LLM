"""Model-free paired analysis. All group selection and comparisons fixed upstream."""

import json, csv, math
from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1] / "run"


def paired(num, den, cluster, seed=22528, B=10000):
    # Ratio estimator, resampling whole articles or whole examples. Columns share draws.
    keys, c = np.unique(cluster, return_inverse=True)
    w = np.zeros((len(keys), len(num)), dtype=np.float64)
    np.add.at(w, c, num.T)
    d = np.bincount(c, weights=den)
    rng = np.random.default_rng(seed)
    res = []
    for j in range(0, B, 200):
        ix = rng.integers(len(keys), size=(min(B - j, 200), len(keys)))
        rows = np.arange(len(ix))[:, None] * len(keys)
        counts = np.bincount((ix + rows).ravel(), minlength=ix.size).reshape(ix.shape)
        res.append((counts @ w) / (counts @ d)[:, None])
    return np.vstack(res)


def measure(x, sim):
    u = np.quantile(sim, [0.025, 0.975], axis=0)
    return [[float(e), float(l), float(r)] for e, l, r in zip(x, u[0], u[1])]


def analyze(name):
    path = ROOT / name
    spec = json.loads((path / "groups.json").read_text())
    cases = json.loads((path / "cases.json").read_text())

    def read(fn):
        with np.load(path / (fn + ".npz")) as f:
            return dict(f)

    comp = {}

    def compare(label, a, b):
        comp[label] = (a, b)

    ix = lambda group: {c["arm"]: c["fit"] for c in cases if c["group"] == group}
    for k in [
        "classic_match",
        "classic_same",
        "classic_near",
        "protect_match",
        "protect_same",
        "protect_near",
        "rehearsal_match",
        "rehearsal_same",
    ]:
        q = list(ix(k).values())
        if len(q) == 2:
            compare(k, *q)
    fix = ix("fixed")
    unit = ix("unit")
    compare("no_to_guard", unit["no"], unit["guard"])
    compare("classic_unit", unit["no"], unit["atg"])
    compare("protect_unit", unit["guard"], unit["guard_atg"])
    for a, b in [
        ("no", "atg"),
        ("no", "rank"),
        ("no", "geom"),
        ("rank", "atg"),
        ("guard", "guard_atg"),
        ("guard", "guard_rank"),
        ("guard", "guard_geom"),
        ("guard_rank", "guard_atg"),
    ]:
        compare(a + "_to_" + b, fix[a], fix[b])
    data = {
        k: read(k)
        for k in [
            "train",
            "dev",
            "sst",
            "wiki",
            "news",
            "base_sst",
            "base_wiki",
            "base_news",
        ]
    }
    diffs = {k: dict(left=a, right=b) for k, (a, b) in comp.items()}

    def store(key, value, sims):
        a, b = np.array(list(comp.values())).T
        for k, ci in zip(comp, measure(value[b] - value[a], sims[:, b] - sims[:, a])):
            diffs[k][key] = ci

    sst = data["sst"]
    n = len(sst["idx"])
    rows = []
    for i in range(len(sst["top"])):
        rows.append(
            dict(
                id=i,
                train=int(data["train"]["em5"][i].sum()),
                dev=int(data["dev"]["em5"][i].sum()),
                n=n,
            )
        )
    base = {}
    for met in ["em5", "em4", "probe", "valid"]:
        value = sst[met].astype(float)
        small = data["base_sst"][met][0].astype(float)
        k = len(small)
        assert np.array_equal(data["base_sst"]["idx"], sst["idx"][:k])
        base[met] = int(small.sum())
        for j, row in enumerate(rows):
            row[met] = int(value[j].sum())
            row[met + "_sub"] = int(value[j, :k].sum())
        sim = paired(value, np.ones(n), sst["idx"])
        store(met, 100 * value.mean(1), 100 * sim)
        delta = value[:, :k] - small
        cis = measure(
            100 * delta.mean(1), 100 * paired(delta, np.ones(k), np.arange(k))
        )
        for j, row in enumerate(rows):
            row[met + "_delta"] = cis[j]
    for label, (a, b) in comp.items():
        delta = sst["em5"][b].astype(int) - sst["em5"][a].astype(int)
        pos, neg = int((delta == 1).sum()), int((delta == -1).sum())
        size = pos + neg
        p = 2 * sum(math.comb(size, i) for i in range(min(pos, neg) + 1)) / 2**size
        diffs[label]["em5_mcnemar"] = {
            "gains": pos,
            "losses": neg,
            "p_two_sided": min(1.0, p),
        }
    base["n"] = k
    for key in ["wiki", "news"]:
        old = data["base_" + key]
        new = data[key]
        n = len(new["idx"])
        k = len(old["idx"])
        t = k * 16
        assert np.array_equal(old["y"], new["y"][:t]) and np.array_equal(
            old["idx"], new["idx"][:k]
        )
        cluster = new["idx"]
        gold = old["top"][0] == old["y"]
        acc = new["top"] == new["y"]
        kept = (acc[:, :t] & gold).reshape(len(rows), k, 16).sum(2)
        denom = gold.reshape(k, 16).sum(1)
        ret = 100 * kept.sum(1) / denom.sum()
        rsim = 100 * paired(kept, denom, cluster[:k])
        nll = new["nll"].astype(float).reshape(len(rows), n, 16).mean(2)
        top = 100 * acc.reshape(len(rows), n, 16).mean(2)
        joint = paired(np.vstack([nll, top]), np.ones(n), cluster)
        loss = nll.mean(1)
        lsim = joint[:, : len(rows)]
        store(key + "_ret", ret, rsim)
        store(key + "_nll", loss, lsim)
        store(key + "_ppl", np.exp(loss), np.exp(lsim))
        store(key + "_acc", top.mean(1), joint[:, len(rows) :])
        base[key] = dict(
            full=n,
            sub=k,
            full_clusters=int(len(set(cluster))),
            sub_clusters=int(len(set(cluster[:k]))),
            correct=int(gold.sum()),
            ppl=float(np.exp(old["nll"].astype(float).mean())),
            acc=float(gold.mean() * 100),
        )
        for j, r in enumerate(rows):
            r[key] = dict(
                ret=float(ret[j]),
                kept=int(kept[j].sum()),
                ppl=float(np.exp(loss[j])),
                acc=float(top[j].mean()),
                ppl_sub=float(np.exp(nll[j, :k].mean())),
                nll=float(loss[j]),
                acc_sub=float(top[j, :k].mean()),
            )
    stats = {}
    for a, b in [("no", "atg"), ("atg", "rank"), ("no", "geom")]:
        stats[a + "_" + b] = dict(
            equal=int(sum(set(x[a]) == set(x[b]) for x in spec["bootstrap"])),
            total=len(spec["bootstrap"]),
            overlap=len(set(spec["groups"][a]) & set(spec["groups"][b])),
        )
    results = dict(
        name=name,
        base=base,
        rows=rows,
        cases=cases,
        diffs=diffs,
        stability=stats,
        groups=spec["groups"],
        norm=spec["norm"],
        verification=json.loads((path / "verify.json").read_text()),
    )
    (path / "summary.json").write_text(json.dumps(results, indent=1))
    with (path / "results.csv").open("w") as out:
        pr = []
        for case in cases:
            r = rows[case["fit"]]
            p = {**case, **{k: v for k, v in r.items() if type(v) == int}}
            for key in ["wiki", "news"]:
                p.update({key + "_" + k: v for k, v in r[key].items()})
            pr.append(p)
        writer = csv.DictWriter(out, fieldnames=list(pr[0]))
        writer.writeheader()
        writer.writerows(pr)
    for k in [
        "classic_match",
        "classic_same",
        "classic_near",
        "protect_match",
        "protect_same",
        "protect_near",
        "rehearsal_match",
        "rehearsal_same",
        "no_to_atg",
        "no_to_guard",
        "guard_to_guard_atg",
    ]:
        if k in diffs:
            print(
                name,
                k,
                " ".join(
                    f"{l}={diffs[k][l][0]:+.4f}"
                    for l in ["em5", "wiki_ret", "news_ret", "wiki_nll", "news_nll"]
                ),
            )


if __name__ == "__main__":
    for m in sys.argv[1:]:
        analyze(m)
