"""Test original A and 5 smaller guard samples on the second set of windows."""

import json

import numpy as np
import torch
from design import D, data, load, m, wt
from measure import measure
from newwindows import CACHE
from torch.nn import functional as F

OUT = data.DIR / "guard"
OUT.mkdir(exist_ok=True)


def fit():
    f, d, g, a, b, scale, _refit, _detail = m.prepared()
    n = len(d["y"])
    dev = len(d["t"])
    x = d["x"]
    h = d["h"]
    keep = torch.cat([torch.arange(n), torch.arange(n + dev, n + dev + 988)])
    X = x[keep, :512].double()
    u, k = torch.unique(d["y"], return_inverse=True)
    Y = F.one_hot(k).float()
    out = m.Emb(f)[u]
    logits = m.layers.norm(h[:n], g) @ out.T
    target = (
        Y
        - 0.12 * (logits.masked_fill(Y.bool(), -torch.inf) / 2).softmax(1)
        + 0.12 * (Y - ((logits / 2).softmax(1) - 1 / Y.shape[1]))
    )
    targets = F.pad(target.double(), (0, 0, 0, len(X) - n))
    M = X.T @ X
    M.diagonal().add_(0.003 * X[:n].square().sum() / n)
    U = load(data.CACHE / "guard.pt")["x"][:, :512].double().reshape(64, 16, 512)
    prev = load(D / "fit.pt")
    raw = np.load(D / "penalties.npz")
    rr = torch.tensor(raw["guard_l"])
    hh = torch.tensor(raw["guard_h"])
    t = 0.435
    bs = []
    rows = []
    pairs = {}
    ids = {}
    for j in range(6):
        family = "A" + str(j)
        pairs[family] = ["guard_rank", "guard_product"]
        if j == 0:
            ix = np.arange(64)
        else:
            rng = np.random.default_rng(64124 + j)
            ix = np.sort(
                np.concatenate(
                    [rng.choice(32, 24, replace=False)]
                    + [
                        32 + label + 4 * rng.choice(8, 6, replace=False)
                        for label in range(4)
                    ]
                )
            )
        ids[family] = ix.tolist()
        Z = U[ix].reshape(-1, 512)
        for arm, score in zip(pairs[family], [rr, rr * hh]):
            w = wt(score[ix], -1)
            A = M + Z.T @ ((4 * w.repeat_interleave(16)[:, None].double()) * Z)
            r = torch.zeros_like(b)
            r[:, :512] = torch.cholesky_solve(
                X.T @ targets, torch.linalg.cholesky(A)
            ).T.float()
            q = r * (scale / m.norm(r, a)) * t
            if j == 0:
                assert (prev["bs"][1 + len(bs)] - q).abs().max() < 1e-6
                q = prev["bs"][1 + len(bs)]
            rows.append(
                {
                    "family": family,
                    "arm": arm,
                    "fit": len(bs),
                    "scale": t,
                    "match": True,
                    "train": None,
                    "dev": None,
                    "norm": m.norm(q, a),
                }
            )
            bs.append(q)
    m.dump(OUT / "fit.pt", {"a": a, "bs": torch.stack(bs)})
    plan = {
        "norm": scale,
        "domains": ["news", "wiki"],
        "contrasts": pairs,
        "rows": rows,
        "ids": ids,
        "exploratory": True,
        "original_counts": [226, 111],
    }
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2))


if __name__ == "__main__":
    m.init()
    with torch.inference_mode():
        fit()
        measure(OUT, ("news", "wiki"), CACHE, True)
        for key in ["em", "labels"]:
            e = np.load(OUT / "em5.npz")[key]
            z = np.load(D / "em5.npz")[key]
            assert (
                np.array_equal(e[:2], z[1:3]) if key == "em" else np.array_equal(e, z)
            )
