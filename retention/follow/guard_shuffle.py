"""Post hoc shuffling test for A. Reuses the initial three evaluation sets."""

import json

import numpy as np
import torch
from design import D, data, load, m, wt
from measure import measure
from torch.nn import functional as F

OUT = data.DIR / "shuffle"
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
    rng = np.random.default_rng(64130)
    family = "S"
    pairs[family] = ["guard_rank", "guard_product"]
    Z = U.reshape(-1, 512)
    arms = ["guard_rank", "guard_product"] + [f"perm{i:02d}" for i in range(19)]
    for j, arm in enumerate(arms):
        ix = (
            np.arange(64)
            if j < 2
            else np.r_[rng.permutation(32), 32 + rng.permutation(32)]
        )
        ids[arm] = ix.tolist()
        w = wt(rr if j == 0 else rr * hh[ix], -1)
        A = M + Z.T @ ((4 * w.repeat_interleave(16)[:, None].double()) * Z)
        r = torch.zeros_like(b)
        r[:, :512] = torch.cholesky_solve(
            X.T @ targets, torch.linalg.cholesky(A)
        ).T.float()
        q = r * (scale / m.norm(r, a)) * t
        if j < 2:
            assert (prev["bs"][1 + j] - q).abs().max() < 1e-6
            q = prev["bs"][1 + j]
        rows.append(
            {
                "family": family,
                "arm": arm,
                "fit": j,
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
        "domains": ["news", "wiki", "ptb"],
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
        measure(OUT, at_fixed_t=True)
        for key in ["em", "labels"]:
            e = np.load(OUT / "em5.npz")[key]
            z = np.load(D / "em5.npz")[key]
            assert (
                np.array_equal(e[:2], z[1:3]) if key == "em" else np.array_equal(e, z)
            )
