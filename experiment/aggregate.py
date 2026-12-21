"""Aggregate local raw results after reproduction. For the released statistics run reanalyze.py."""

import csv
import json
import math
from pathlib import Path

import numpy as np

from paired_new import compare

R = Path("results")


def read(name):
    return list(csv.DictReader((R / (name + ".csv")).open(encoding="utf-8-sig")))


def js(name):
    return json.loads((R / (name + ".json")).read_text())


def save(name, records):
    with (R / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)


def by(name):
    return {v["model"]: v for v in read(name)}


def getpair(c="primary", seed=0):
    p = sorted(
        [
            row
            for row in read("comparison_plan")
            if row["criterion"] == c and row["seed"] == str(seed)
        ],
        key=lambda z: z["alpha"],
    )
    assert len(p) == 2
    return [u["model"] for u in p]


def ptb():
    data = np.load(R / "ptb_tokens.npz")
    names = data["names"].tolist()
    assert len(set(data["rows"])) == 512 and len(names) == 11
    pred = data["pred"]
    correct = data["correct"]
    losses = data["loss"].astype(float)
    assert pred.shape == losses.shape == (len(names), 8192)
    summary = []
    pairs = []
    v = {}
    for j, part in enumerate(["new", "previous"]):
        sl = slice(j * 4096, (j + 1) * 4096)
        for k, m in enumerate(names):
            t = pred[k, sl]
            ref = pred[0, sl]
            ans = correct[sl]
            right = t == ans
            old = ref == ans
            n = losses[k, sl]
            arr = lambda x: x.reshape(256, 16).mean(1)
            v[m] = dict(
                ppl=arr(n),
                nll=arr(n),
                ret=arr(100 * (t == ref)),
                acc=arr(100 * right),
                vs_local=arr(100 * (t == pred[1, sl])),
            )
            q = dict(
                part=part,
                model=m,
                ppl=math.exp(n.mean()),
                nll=n.mean(),
                ret_n=int((t == ref).sum()),
                ret=v[m]["ret"].mean(),
                correct=int(right.sum()),
                acc=v[m]["acc"].mean(),
                lost=int((old & ~right).sum()),
                gained=int((~old & right).sum()),
                local_ret=v[m]["vs_local"].mean(),
            )
            summary.append(q)
        for criterion in ["primary", "230", "same_gain_equal", "same_gain", "seed3511"]:
            a, b = getpair(criterion) if criterion != "seed3511" else getpair("primary", 3511)
            for metric in v[a]:
                p = compare(
                    v[b][metric], v[a][metric], transform="ppl" if metric == "ppl" else "mean"
                )
                pairs.append(dict(part=part, criterion=criterion, off=a, on=b, metric=metric, **p))
    save("ptb_summary", summary)
    save("ptb_pairs", pairs)
    return summary, pairs


def sst():
    s = read("sst_cases")
    m = by("sst_summary")
    sets = {}
    seq = []
    for k, r in m.items():
        scores = [x for x in s if x["model"] == k]
        assert [int(x["id"]) for x in scores] == list(range(872))
        sets[k] = np.array([int(x["hit"]) for x in scores])
        assert sets[k].sum() == int(r["match"])
    for label in ["primary", "230", "same_gain_equal", "same_gain", "seed3511"]:
        a, b = getpair(label) if label != "seed3511" else getpair("primary", 3511)
        p = compare(100 * sets[b], 100 * sets[a])
        seq.append(
            dict(
                criterion=label,
                off=a,
                on=b,
                won=int((sets[b] > sets[a]).sum()),
                lost=int((sets[b] < sets[a]).sum()),
                **p,
            )
        )
    save("sst_pairs", seq)


def sweep():
    data = read("matched_sweep")
    out = []
    for k in ("230", "231", "all"):
        rows = [r for r in data if k == "all" or r["train"] == k]
        for metric in ("ppl", "ret", "acc"):
            delta = np.array([float(r[metric + "1"]) - float(r[metric + "0"]) for r in rows])
            wins = delta < 0 if metric == "ppl" else delta > 0
            out.append(
                dict(
                    train=k,
                    metric=metric,
                    n=len(rows),
                    better=int(wins.sum()),
                    ties=int((delta == 0).sum()),
                    median=np.median(delta),
                    min=delta.min(),
                    max=delta.max(),
                )
            )
    save("sweep_summary", out)


def direct():
    d = np.load(R / "ptb_direct.npz")
    ref = np.load(R / "ptb_tokens.npz")
    old = d["names"].tolist()
    kl = []
    for criterion in ("primary", "230", "same_gain_equal"):
        a, b = getpair(criterion)
        v = lambda k: d["kl"][old.index(k)].reshape(256, 16).mean(1)
        kl.append(dict(criterion=criterion, off=v(a).mean(), on=v(b).mean(), **compare(v(b), v(a))))
    save("ptb_kl", kl)
    for k, tag in enumerate(old):
        i = ref["names"].tolist().index(tag)
        dr = abs(d["loss"][k] - ref["loss"][i, :4096])
        print(
            tag,
            "mean NLL difference %.3g" % dr.mean(),
            "changed top",
            int((d["top"][k] != ref["pred"][i, :4096]).sum()),
        )
        assert dr.mean() < 1e-4


def validate():
    train = by("train_scores")
    for p in read("comparison_plan"):
        assert p["train"] == train[p["model"]]["train"] and p["dev_all"] == train[p["model"]]["dev"]
    for p in js("merged_check"):
        assert p["same"] == p["generated"] and int(train[p["model"]]["train"]) == p["train"]
    for tab in ["train", "ptb", "sst"]:
        assert all(q[0] == 0 and np.isfinite(q[1]) for q in js(tab + "_check")["verification"])
    z = np.load(R / "training_curve.npz")
    settle = read("matched_sweep")
    assert len(settle) == 40
    for row in settle:
        level = float(row["level"])
        k = np.where(np.abs(z["levels"] - level) < 1e-8)[0][0]
        assert all(int(row["train"]) == a for a in z["train"][:, k])
    tokens = np.load(R / "ptb_tokens.npz")
    extra = np.load(R / "sweep_tokens.npz")
    ref = tokens["pred"][0, :4096]
    gold = tokens["correct"][:4096]
    for j, row in enumerate(settle):
        for alpha in (0, 1):
            v = 2 * j + alpha
            assert (
                abs(
                    float(row["ppl" + str(alpha)])
                    - math.exp(extra["nll"][v].mean(dtype=np.float64))
                )
                < 1e-6
            )
            assert np.isclose(float(row["ret" + str(alpha)]), (extra["top"][v] == ref).mean() * 100)
            assert np.isclose(
                float(row["acc" + str(alpha)]), (extra["top"][v] == gold).mean() * 100
            )
    for alpha, k in enumerate(getpair("same_gain_equal")):
        i = tokens["names"].tolist().index(k)
        u = next(j for j, row in enumerate(settle) if abs(float(row["level"]) - 0.84) < 1e-8)
        assert (tokens["pred"][i, :4096] == extra["top"][2 * u + alpha]).all()
    print(
        "Rechecked model recipes, matched points, calibration, 40 scales, PTB predictions and generated answers"
    )


if __name__ == "__main__":
    ptb()
    sst()
    sweep()
    direct()
    validate()
