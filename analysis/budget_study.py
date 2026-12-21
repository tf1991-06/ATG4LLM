"""Post-hoc sweep of all budgets, fixed gain 0.84. Run from experiment/.

Keep the exact common checkpoint, pilot scores, PTB rows and SST prefixes.
Report all budgets with no additional model or hyperparameter selection.
"""

import csv
import math

import matched as m
import numpy as np
import torch
from ablate_score import select
from vocab import evaluate


def directions():
    with (m.OUT / "group_scores.csv").open(encoding="utf-8-sig") as f:
        data = sorted(
            [r for r in csv.DictReader(f) if int(r["seed"]) == 0], key=lambda r: int(r["group"])
        )
    assert len(data) == 28
    costs = [
        None,
        [float(r["half"]) for r in data],
        [math.log2(max(2.0, float(r["r"]))) for r in data],
        [float(r["cost"]) for r in data],
    ]
    unique = {}
    rows = []
    for k in range(1, 29):
        for label, price in zip(("none", "perimeter", "log_rank", "product"), costs):
            groups = tuple(sorted(select(data, price, k)))
            assert len(groups) == k
            j = unique.setdefault(groups, len(unique))
            rows.append({"k": k, "method": label, "groups": " ".join(map(str, groups)), "uid": j})
    return unique, rows


def run():
    gains, rows = directions()
    f, train, g, a, _, scale, refit, _ = m.prepared()
    bs = torch.stack([refit(groups) * 0.84 for groups in gains])
    m.log("unique fits", len(bs))
    e = m.matrix(f)
    p = m.reduced(g, a, e)
    d = m.add(m.readkey(m.LAST), m.LAST, f)

    def predict(x, h, y):
        ans = []
        loss = []
        for i in range(0, len(y), 96):
            s = slice(i, i + 96)
            z = (h[s] * (1 + g)) @ e.T
            v = x[s] @ bs.transpose(1, 2)
            norm = torch.rsqrt((h[s] + v @ a.T).square().mean(-1) + 1e-6)
            ids, nll = evaluate(z, v, p, norm, y[s])
            ans.append(ids)
            loss.append(nll)
        return torch.cat(ans, 1), torch.cat(loss, 1)

    y = train["y"]
    train_pred, _ = predict(train["x"][: len(y)], train["h"][: len(y)], y)
    tr = (train_pred == y).reshape(len(bs), -1, 5).all(2).sum(1)
    m.log("train done")
    data = m.readstate("test")
    # Following the gold prefix is sufficient for the exact-match indicator.
    label = data["label"]
    j = torch.arange(len(label))[:, None]
    idx = torch.stack(
        [
            torch.zeros_like(label),
            torch.ones_like(label),
            2 + 0 * label,
            3 + 2 * label,
            4 + 2 * label,
        ],
        1,
    )
    targets = torch.tensor(m.RESP)[label].flatten()
    x = data["x"][j, idx].reshape(-1, 3584)
    h = torch.addmm(data["res"][j, idx].reshape(-1, 1024), x, d.T)
    pred, _ = predict(x, h, targets)
    hits = (pred == targets).reshape(len(bs), -1, 5).all(2).sum(1)
    m.log("sst done")
    ptb = m.readstate("ptb_plain")
    x = ptb["x"][:4096]
    t = ptb["t"][:4096]
    h = torch.addmm(ptb["res"][:4096], x, d.T)
    pred, loss = predict(x, h, t)
    ref = np.load(m.OUT / "ptb_tokens.npz")
    assert ref["names"][0] == "base"
    orig = torch.tensor(ref["pred"][0, :4096])
    assert (orig == t).sum() == 977
    for row in rows:
        i = row["uid"]
        row.update(
            gain=0.84,
            norm=scale * 0.84,
            train=int(tr[i]),
            sst=int(hits[i]),
            kept=int(((pred[i] == t) & (orig == t)).sum()),
            ptb_correct=int((pred[i] == t).sum()),
            same=int((pred[i] == orig).sum()),
            ppl=math.exp(float(loss[i].double().mean())),
        )
        if row["k"] == 4:
            print(row, flush=True)
            assert row["train"] == 231
            assert row["kept"] == (848 if row["method"] in ("log_rank", "product") else 803)
    m.savecsv(m.OUT / "budgets.csv", rows)
    m.log("done", len(rows))


if __name__ == "__main__":
    m.init()
    with torch.inference_mode():
        run()
