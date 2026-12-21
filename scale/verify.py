"""Check point estimates and group selection offline using Python's standard library."""

import csv
import math
from pathlib import Path
from statistics import median
import sys


def same(x, y):
    if not math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"Mismatch {x} vs. {y}")


def groups(scores, rule):
    values = {}
    for row in scores:
        d = float(row["half"])
        r = math.log2(max(2, float(row["r"])))
        cost = {"no": 0.0, "atg": d * r, "rank": r, "geom": d}[rule]
        values[row["group"]] = (float(row["gain"]) - float(row["kl"]), cost)
    normalizer = median(c for _, c in values.values()) or 1.0
    benefit = {i: g / (1 + c / normalizer) for i, (g, c) in values.items() if g > 0}
    return sorted(benefit, key=benefit.get, reverse=True)[:4]


def verify(directory):
    if not __debug__:
        raise RuntimeError("Run Python without -O to check matches")

    def rows(key):
        with (directory / (key + ".csv")).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    for base in rows("base"):
        model = base["model"]

        def subset(key):
            return [r for r in rows(key) if r["model"] == model]

        fits = {r["id"]: r for r in subset("fits")}
        scores = subset("scores")
        arms = subset("arms")
        pairs = subset("comparisons")
        assert len(scores) == {"2B": 48, "4B": 72, "9B": 96}[model]
        assert len(fits) == len(subset("fits")) and set(fits) == {
            r["fit"] for r in arms
        }
        for err in ("mismatches", "train_mismatches", "dev_mismatches"):
            same(base["control_" + err], 0)
        for arm in arms:
            if arm["arm"] == "local":
                continue
            rule = arm["arm"] if not arm["arm"].startswith("guard") else "no"
            assert arm["cols"].split() == groups(scores, rule)
            for key in ("train", "dev"):
                same(arm[key], fits[arm["fit"]][key])
        for r in fits.values():
            same(r["n"], 872)
            for src in ("wiki_", "news_"):
                same(
                    r[src + "ret"],
                    100 * int(r[src + "kept"]) / int(base[src + "correct"]),
                )
                same(r[src + "ppl"], math.exp(float(r[src + "nll"])))
        for pair in pairs:
            a, b = [fits[pair[k]] for k in ("left", "right")]
            for key in [
                "em5",
                "em4",
                "valid",
                "probe",
                "wiki_ret",
                "news_ret",
                "wiki_nll",
                "news_nll",
                "wiki_acc",
                "news_acc",
                "wiki_ppl",
                "news_ppl",
            ]:
                factor = 1 if "_" in key else 100 / 872
                same(pair[key], factor * (float(b[key]) - float(a[key])))
                assert float(pair[key + "_lo"]) <= float(pair[key + "_hi"])
            wins, losses = [int(pair["em5_mcnemar_" + k]) for k in ("gains", "losses")]
            same(wins - losses, int(b["em5"]) - int(a["em5"]))
            n = wins + losses
            exact = (
                2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
            )
            same(pair["em5_mcnemar_p_two_sided"], min(1, exact))
            name = pair["contrast"]
            if not name.endswith(("_match", "_same", "_near")):
                continue
            left, right = [c for c in arms if c["group"] == name]
            assert (a["id"], b["id"]) == (left["fit"], right["fit"])
            if not name.endswith("_near"):
                same(a["train"], b["train"])
            if not name.endswith("_match"):
                same(left["t"], right["t"])
            print(
                model,
                name,
                f"train {a['train']}/{b['train']}  EM5 {a['em5']}/{b['em5']}",
                f"retention changes (pp)  Wiki {float(pair['wiki_ret']):+.2f}  News {float(pair['news_ret']):+.2f}",
            )
        print(f"{model} passed ({len(fits)} distinct fits, {len(pairs)} contrasts).")


if __name__ == "__main__":
    verify(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("reference")
    )
