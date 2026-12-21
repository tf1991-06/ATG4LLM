"""Paired, stratified cluster bootstrap. No model or dataset downloads required."""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(
    os.getenv("ATG_RETENTION_RUN", Path(__file__).resolve().parent / "run")
).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
B = 10000


def save(dest, rows):
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(d, orig=None):
    if orig is None:
        orig = d
    rng = np.random.default_rng(64123)
    plan = json.loads((d / "plan.json").read_text())
    arms = plan["rows"]
    em = np.load(d / "em5.npz")["em"]
    n = len(em)

    def draws(k):
        return rng.multinomial(k, np.full(k, 1 / k), size=B).astype("d")

    eb = draws(em.shape[1]) @ em.T * (100 / em.shape[1])
    sums = []
    stats = {}
    boots = {}
    domains = plan.get("domains", ["news", "wiki", "ptb"])
    count = 1 if plan.get("exploratory", False) else len(plan["contrasts"])
    for name in domains:
        z = np.load(d / (name + ".npz"))
        idx = np.load(orig / (name + "_indices.npz"))["cluster"]
        g = np.unique(idx, return_inverse=True)[1].repeat(16)
        k = g.max() + 1
        m = draws(k)
        if "correct" in z:  # release format omits text tokens
            acc = z["correct"]
            agree = z["agree"]
            l = z["nll"].astype(float)
            keep = acc[-1]
        else:
            pre = np.load(orig / (name + "_orig.npz"))
            y = z["target"]
            keep = pre["top"] == y
            assert np.array_equal(y, np.load(orig / (name + ".npz"))["target"])
            predictions = np.vstack([z["top"], pre["top"]])
            acc = predictions == y
            agree = predictions == predictions[-1]
            l = np.vstack([z["nll"], pre["nll"]]).astype(float)
        assert acc.shape == l.shape == agree.shape == (n + 1, len(g))

        def cs(x, g=g, k=k):
            v = np.zeros((k, len(x)))
            np.add.at(v, g, x.T)
            return v

        mat = {
            "NLL": l,
            "R_pp": 100.0 * (acc & keep),
            "D": np.maximum(0, l - l[-1]),
            "agree_pp": 100.0 * agree,
            "accuracy_pp": 100.0 * acc,
        }
        stats[name] = {}
        boots[name] = {}
        for metric, arr in mat.items():
            den = cs((keep if metric == "R_pp" else np.ones(len(g)))[None])
            num = cs(arr)
            stats[name][metric] = num.sum(0) / den.sum()
            boots[name][metric] = (m @ num) / (m @ den)
        for r in arms + [
            {
                "family": "original",
                "arm": "original",
                "fit": -1,
                "scale": 0,
                "match": False,
                "train": "",
                "dev": "",
                "norm": 0,
            }
        ]:
            i = r["fit"]
            a = {metric: values[i] for metric, values in stats[name].items()}
            sums.append(
                {
                    **r,
                    "dataset": name,
                    "clusters": k,
                    "tokens": len(g),
                    "base_correct": int(keep.sum()),
                    "kept": int((acc[i] & keep).sum()),
                    "SST_EM5": int(em[i].sum()) if i >= 0 else "",
                    **a,
                    "delta_from_original": a["NLL"] - l[-1].mean(),
                    "PPL": np.exp(a["NLL"]),
                }
            )
    for obj in (stats, boots):
        obj["macro"] = {
            key: np.mean([obj[name][key] for name in domains], axis=0)
            for key in obj[domains[0]]
        }
    save(d / "summary.csv", sums)
    paired = []
    for f, (left, right) in plan["contrasts"].items():
        for choice in [True, False]:
            rows = {
                r["arm"]: r for r in arms if r["family"] == f and r["match"] == choice
            }
            if not rows:
                continue
            for ctrl, a in rows.items():
                if ctrl == right:
                    continue
                b = rows[right]
                i = a["fit"]
                j = b["fit"]
                e = eb[:, j] - eb[:, i]
                equal = choice and ctrl == left
                md = {
                    "family": f,
                    "matched_scale": choice,
                    "scale": a["scale"],
                    "control": ctrl,
                    "treatment": right,
                    "control_id": i,
                    "treatment_id": j,
                    "train0": a["train"],
                    "train1": b["train"],
                    "dev0": a["dev"],
                    "dev1": b["dev"],
                    "sst0": int(em[i].sum()),
                    "sst1": int(em[j].sum()),
                    "sst_gained": int((em[j] & ~em[i]).sum()),
                    "sst_lost": int((em[i] & ~em[j]).sum()),
                    "sst_pp": 100 * (em[j].mean() - em[i].mean()),
                    "sst_lo95": np.quantile(e, 0.025),
                    "sst_hi95": np.quantile(e, 0.975),
                    "sst_pass": np.quantile(e, 0.025) > -1,
                }
                for name in domains + ["macro"]:
                    for metric, s in stats[name].items():
                        v = boots[name][metric]
                        diff = v[:, j] - v[:, i]
                        lo, hi, lo3, hi3 = np.quantile(
                            diff, [0.025, 0.975, 0.025 / count, 1 - 0.025 / count]
                        )
                        main = (
                            equal
                            and name == "macro"
                            and metric == "NLL"
                            and (not plan.get("exploratory", False) or f == "A0")
                        )
                        r = dict(
                            **md,
                            domain=name,
                            metric=metric,
                            baseline=s[i],
                            method=s[j],
                            delta=s[j] - s[i],
                            lo95=lo,
                            hi95=hi,
                            primary=main,
                            lo_fwer=lo3 if main else "",
                            hi_fwer=hi3 if main else "",
                        )
                        paired.append(r)
                        if main or (
                            name == "macro" and metric == "NLL" and ctrl == left
                        ):
                            print(
                                f,
                                ctrl,
                                right,
                                "t",
                                a["scale"],
                                "SST",
                                md["sst0"],
                                md["sst1"],
                                np.round([md["sst_lo95"], md["sst_hi95"]], 3),
                                "dNLL+CI(family)",
                                np.round([r["delta"], lo3, hi3], 7),
                            )
    save(d / "paired.csv", paired)


if __name__ == "__main__":
    if "--shuffle" in sys.argv:
        run(ROOT / "shuffle", ROOT / "out")
    elif "--guard" in sys.argv:
        run(ROOT / "guard", ROOT / "extension")
    else:
        run(ROOT / ("extension" if "--ext" in sys.argv else "out"))
