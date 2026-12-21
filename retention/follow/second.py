"""Strict train + development match with held-out article/row test. See PLAN2.md."""

import json
import sys

import measure
import numpy as np
import torch
from design import D, gram, load, m, wt
from newwindows import CACHE, T
from torch.nn import functional as F


def fit():
    scores = np.load(D / "curves.npz")
    i, j = [scores["names"].tolist().index(x) for x in ("uniform", "group_half")]
    train, dev = scores["train"], scores["dev"]
    ok = np.flatnonzero((train[i] == train[j]) & (dev[i] == dev[j]))
    idx = min(ok, key=lambda k: (-train[i, k], -dev[i, k], scores["levels"][k]))
    t = scores["levels"][idx]
    assert t == 1.015 and train[i, idx] == 241 and dev[i, idx] == 114
    f, d, g, a, _b, scale, _refit, detail = m.prepared()
    n = len(d["y"])
    dev_n = len(d["t"])
    x = d["x"]
    h = d["h"]
    keep = torch.cat([torch.arange(n), torch.arange(n + dev_n, n + dev_n + 988)])
    X = x[keep].double()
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
    rho = 0.003 * float(X[:n].square().sum() / n)

    def solve(p):
        W = X / p.repeat_interleave(128).double()
        M = W @ X.T
        M.diagonal().add_(rho)
        return (torch.cholesky_solve(targets, torch.linalg.cholesky(M)).T @ W).float()

    g0 = gram(x[2:n:5].reshape(256, 28, 128).transpose(0, 1))[0]
    h0 = gram(h[2:n:5])[0]
    y0 = gram(Y[2:n:5])[0]
    xh = (g0 - h0).norm(dim=1)
    xy = (g0 - y0).norm(dim=1)
    half = 0.5 * (xh + xy + (h0 - y0).norm())
    assert torch.equal(half, torch.tensor(detail["half"]))
    penalties = np.load(D / "penalties.npz")
    p = {"uniform": torch.ones(28)}
    for name in ["group_half", "group_rank", "group_product"]:
        p[name] = torch.tensor(penalties[name][::128])
    p.update(edge_xh=wt(xh), edge_xy=wt(xy))
    rng = np.random.default_rng(64124)
    for r in range(19):
        p[f"perm{r:02d}"] = p["group_half"][rng.permutation(28)]
    rows = []
    bs = []
    prev = load(D / "fit.pt")
    for i, (name, penalty) in enumerate(p.items()):
        value = solve(penalty)
        q = value * (scale / m.norm(value, a)) * t
        if i < 4:
            assert (q - prev["bs"][[12, 15, 13, 14][i]] * (t / 0.84)).abs().max() < 1e-6
        rows.append(
            {
                "family": "H",
                "arm": name,
                "fit": i,
                "scale": t,
                "match": True,
                "train": None,
                "dev": None,
                "norm": m.norm(q, a),
            }
        )
        bs.append(q)
        m.log("extension fit", i, name)
    np.savez_compressed(T / "penalties.npz", xh=xh, xy=xy, h=half, **p)
    m.dump(T / "fit.pt", {"a": a, "bs": torch.stack(bs)})
    plan = {
        "norm": scale,
        "choices": {"H": t},
        "contrasts": {"H": ["uniform", "group_half"]},
        "rows": rows,
        "domains": ["news", "wiki"],
    }
    (T / "plan.json").write_text(json.dumps(plan, indent=2))


if __name__ == "__main__":
    m.init()
    with torch.inference_mode():
        if sys.argv[1] == "fit":
            fit()
        elif sys.argv[1] == "evaluate":
            measure.measure(T, ("news", "wiki"), CACHE, True)
        elif sys.argv[1] == "base":
            measure.base(T, ("news", "wiki"), CACHE)
        elif sys.argv[1] == "free":
            import verify_free

            verify_free.run(T)
        else:
            raise ValueError(sys.argv)
