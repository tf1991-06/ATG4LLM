"""Reduce local reruns to aggregate reference tables, without benchmark tokens."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def flatten(a):
    for key, value in a.items():
        if isinstance(value, dict):
            for k, v in flatten(value):
                yield f"{key}_{k}", v
        elif isinstance(value, list):
            for suffix, v in zip(("", "_lo", "_hi"), value, strict=True):
                yield key + suffix, v
        else:
            yield key, value


def export(source, dest, sizes):
    tables = {s: [] for s in ("base", "fits", "arms", "comparisons", "scores")}
    for name in sizes:
        directory = source / name
        d = json.loads((directory / "summary.json").read_text())
        assert d["name"] == name
        nl = json.loads((directory / "newline.json").read_text())
        with np.load(directory / "newline.npz") as f:
            blank = f["path"]
            nl.update(
                think=int((blank[:, 1] == 248068).sum()),
                other_end=int((blank[:, 5] == 248044).sum()),
            )
        main = dict(model=name, **dict(flatten(d["base"])), ref_norm=d["norm"])
        main.update(
            flatten(dict(blank=nl, control=d["verification"], stability=d["stability"]))
        )
        tables["base"].append(main)
        with np.load(directory / "pilot.npz") as f:
            for j, (g, k, h, r) in enumerate(
                zip(f["gains"].mean(1), f["kl"].mean(1), f["half"], f["r"], strict=True)
            ):
                tables["scores"].append(
                    dict(model=name, group=j, gain=g, kl=k, half=h, r=r)
                )
        for row in d["rows"]:
            tables["fits"].append(
                dict(
                    model=name,
                    **dict(
                        flatten(
                            {k: v for k, v in row.items() if not k.endswith("_delta")}
                        )
                    ),
                )
            )
        with np.load(directory / "curve.npz") as curve:
            for c in d["cases"]:
                arm = c["arm"]
                g = d["groups"].get(
                    arm, d["groups"]["no"] if arm.startswith("guard") else []
                )
                row = dict(
                    model=name,
                    **c,
                    cols=" ".join(map(str, g)),
                    peak_to_2="",
                    peak_to_16="",
                )
                if arm != "local":
                    tr = curve["tr"][list(curve["arms"]).index(arm)]
                    row.update(peak_to_2=int(tr[:381].max()), peak_to_16=int(tr.max()))
                tables["arms"].append(row)
        for key, pair in d["diffs"].items():
            tables["comparisons"].append(
                dict(model=name, contrast=key, **dict(flatten(pair)))
            )
    dest.mkdir(exist_ok=True, parents=True)
    for key, rows in tables.items():
        with (dest / (key + ".csv")).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", nargs="+", choices=["2B", "4B", "9B"])
    parser.add_argument("--source", type=Path, default=ROOT / "run")
    parser.add_argument("--dest", type=Path, default=ROOT / "run" / "tables")
    a = parser.parse_args()
    export(a.source, a.dest, a.sizes)
