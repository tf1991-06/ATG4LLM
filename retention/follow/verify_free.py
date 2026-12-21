"""Greedy, unconstrained, five steps on a deterministic subset. Compare to exact path scoring."""

import csv
import json

import numpy as np
import torch
from design import D, load, m
from matched import RESP, dec, generate, groupset


def run(d=D):
    cfg = json.loads((d / "plan.json").read_text())
    fits = load(d / "fit.pt")
    cached = np.load(d / "em5.npz")
    w = m.prepare("plain")
    L = w[m.LAST]
    seq, y = groupset()["test"]
    ids = np.sort(
        np.random.default_rng(64123).choice(len(seq), size=32, replace=False)
    ).tolist()
    records = []
    for r in cfg["rows"]:
        if not r["match"] or r["arm"] not in cfg["contrasts"][r["family"]]:
            continue
        i = r["fit"]
        w[m.LAST] = L + fits["a"] @ fits["bs"][i]
        p = generate(w, [seq[j] for j in ids], steps=5)
        for j, t in zip(ids, p.tolist()):
            target = RESP[int(y[j])]
            records.append(
                {
                    "fit": i,
                    "arm": r["arm"],
                    "id": j,
                    "ids": " ".join(map(str, t)),
                    "output": dec(t),
                    "expected": dec(target),
                    "correct": t == target,
                    "fast_exact_match": bool(cached["em"][i, j]),
                    "same": t == cached["tokens"][i, j].tolist(),
                    "valid_branch": bool(cached["legal"][i, j]),
                }
            )
        m.log("free", r["arm"], len(records))
    with (d / "greedy.csv").open("w", newline="") as o:
        writer = csv.DictWriter(o, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    errors = sum(r["correct"] != r["fast_exact_match"] for r in records)
    m.log("mismatch fast exact vs free", errors, len(records))
    assert records and errors == 0


if __name__ == "__main__":
    m.init()
    with torch.inference_mode():
        run()
