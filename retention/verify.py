"""Verify the published aggregates with Python 3.12. Optionally compare a new run."""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"
STUDIES = {"out": 24576, "extension": 16208, "guard": 16208, "shuffle": 24576}
# Include all arm scores. Avoid repeating the SST metadata for every domain.
FIELDS = [
    "family",
    "matched_scale",
    "scale",
    "control",
    "treatment",
    "train0",
    "train1",
    "dev0",
    "dev1",
    "sst0",
    "sst1",
    "sst_gained",
    "sst_lost",
    "sst_pp",
    "sst_lo95",
    "sst_hi95",
    "sst_pass",
    "domain",
    "metric",
    "baseline",
    "method",
    "delta",
    "lo95",
    "hi95",
    "primary",
    "lo_fwer",
    "hi_fwer",
]


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, context):
    if not condition:
        raise ValueError(context)


def close(x, y, tol=1e-9):
    return math.isclose(float(x), float(y), rel_tol=tol, abs_tol=tol)


def combine(root):
    scores, pairs = [], []
    for study in STUDIES:
        for row in read(root / study / "summary.csv"):
            scores.append({"study": study, **row})
        for row in read(root / study / "paired.csv"):
            pairs.append({"study": study, **{f: row[f] for f in FIELDS}})
    return scores, pairs


def export(root, dest):
    dest.mkdir(parents=True, exist_ok=False)
    for name, rows in zip(("summary", "pairs"), combine(root)):
        with (dest / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def validate(scores, pairs):
    arms = {}
    base = {}
    for r in scores:
        s, d = r["study"], r["dataset"]
        require(close(r["R_pp"], 100 * int(r["kept"]) / int(r["base_correct"])), r)
        require(close(r["PPL"], math.exp(float(r["NLL"]))), r)
        key = (s, r["family"], r["scale"], r["arm"])
        group = arms.setdefault(key, {})
        require(d not in group, key)
        group[d] = r
        if r["fit"] == "-1":
            base[s, d] = r
    for key, rows in arms.items():
        require(sum(int(r["tokens"]) for r in rows.values()) == STUDIES[key[0]], key)
        for d, r in rows.items():
            b = base[key[0], d]
            require(r["base_correct"] == b["base_correct"], key)
            require(
                close(float(r["NLL"]) - float(b["NLL"]), r["delta_from_original"]), key
            )
    require(len(arms) == 88, len(arms))
    seen = set()
    for r in pairs:
        k = r["study"], r["family"], r["scale"]
        dom, metric = r["domain"], r["metric"]
        full = (*k, r["control"], r["treatment"], dom, metric)
        require(full not in seen, full)
        seen.add(full)
        values = []
        for j, (arm, score) in enumerate(
            [("control", "baseline"), ("treatment", "method")]
        ):
            rows = arms[(*k, r[arm])]
            used = list(rows.values()) if dom == "macro" else [rows[dom]]
            require(close(fmean(float(x[metric]) for x in used), r[score]), full)
            for src, dst in [("train", "train"), ("dev", "dev"), ("SST_EM5", "sst")]:
                require(all(x[src] == r[dst + str(j)] for x in used), full)
            values.append(float(used[0]["norm"]))
        require(close(*values, tol=1e-6), full)
        require(close(float(r["method"]) - float(r["baseline"]), r["delta"]), full)
        gap = int(r["sst1"]) - int(r["sst0"])
        require(gap == int(r["sst_gained"]) - int(r["sst_lost"]), full)
        require(close(100 * gap / 872, r["sst_pp"]), full)
        require(float(r["lo95"]) <= float(r["hi95"]), full)
        if r["primary"] == "True":
            require(
                r["train0"] == r["train1"] and dom == "macro" and metric == "NLL", full
            )
            require(float(r["lo_fwer"]) <= float(r["lo95"]) + 1e-12, full)
            require(float(r["hi_fwer"]) >= float(r["hi95"]) - 1e-12, full)
    require(len(pairs) == 1250, len(pairs))
    for r in pairs:
        if r["primary"] == "True":
            print(
                r["study"],
                r["family"],
                "NLL",
                format(float(r["delta"]), "+.6f"),
                "SST",
                r["sst0"],
                "to",
                r["sst1"],
            )
    for study, family, expected in [("shuffle", "S", 2), ("extension", "H", 15)]:
        group = [
            r
            for r in pairs
            if r["study"] == study
            and r["family"] == family
            and r["control"].startswith("perm")
            and r["domain"] == "macro"
            and r["metric"] == "NLL"
        ]
        require(
            len(group) == 19 and sum(float(r["delta"]) > 0 for r in group) == expected,
            study,
        )
    print(
        "Checked", len(scores), "domain summaries and", len(pairs), "paired estimates."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, help="Root of completed run with four result directories"
    )
    parser.add_argument(
        "--export", type=Path, help="Export the supplied run into a new directory"
    )
    args = parser.parse_args()
    if args.export:
        if args.run is None:
            parser.error("--export needs --run")
        export(args.run, args.export)
        return
    expected = read(REF / "summary.csv"), read(REF / "pairs.csv")
    validate(*expected)
    if args.run:
        computed = combine(args.run)
        for rows, rerun in zip(expected, computed):
            require(len(rows) == len(rerun), "Different row counts")
            for i, (a, b) in enumerate(zip(rows, rerun)):
                for k, v in a.items():
                    if v == b[k]:
                        continue
                    try:
                        ok = close(v, b[k], tol=1e-6)
                    except ValueError:
                        ok = False
                    require(ok, (i, k, v, b[k]))
        print("Rerun matches published tables to tolerance 1e-6.")


if __name__ == "__main__":
    main()
