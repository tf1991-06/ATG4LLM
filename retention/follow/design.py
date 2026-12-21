"""Fit and match using only the previously learned task features and the guard split."""

import json

import getdata as data
import matched as m
import numpy as np
import torch
from threshold import intervals
from torch.nn import functional as F

D = data.OUT
load = lambda p: torch.load(p, weights_only=True)
comparisons = {
    "A": ("guard_rank", "guard_product"),
    "B": ("group_rank", "group_product"),
    "C": ("uniform", "column_half"),
}


def unit(x):
    return F.normalize(x, dim=-1)


def gram(x):
    z = x - x.mean(-2, keepdim=True)
    k = z @ z.transpose(-2, -1)
    return unit(k.flatten(-2)), (
        k.diagonal(dim1=-1, dim2=-2).sum(-1).square() / k.square().sum((-1, -2))
    ).clamp_min(2).log2()


def wt(x, sign=1):
    z = x.log()
    w = (sign * (z - z.mean()) / z.std().clamp_min(1e-6)).clamp(-1.5, 1.5).exp()
    return w / w.mean()


def rankwt(d):
    q = (d.argsort(stable=True).argsort().double() + 0.5) / len(d)
    p = (3 * (q - 0.5)).exp()
    return p / p.mean()


def columns(X, H, Y):
    # K_j=vv^T for centered, unit-norm v. <K_j,K>=v^T K v.
    h, _ = gram(H.double())
    y, _ = gram(Y.double())
    v = unit((X - X.mean(0)).T)

    def edge(k):
        return (
            (2 - 2 * (v * (v @ k.reshape(len(X), len(X)))).sum(1)).clamp_min(0).sqrt()
        )

    hx = edge(h)
    yx = edge(y)
    half = (hx + yx + (h - y).norm()) * 0.5
    perm = torch.from_numpy(np.random.default_rng(64123).permutation(len(half)))
    for j in (0, 101, 2015):
        k = gram(X[:, j : j + 1])[0]
        assert (
            abs(0.5 * ((k - h).norm() + (k - y).norm() + (h - y).norm()) - half[j])
            < 1e-7
        )
    return {
        "column_half": rankwt(half),
        "column_xh": rankwt(hx),
        "column_xy": rankwt(yx),
        "column_shuffle": rankwt(half[perm]),
    }, (hx, yx, half)


def compute():
    f, d, g, a, b, scale, _refit, detail = m.prepared()
    n = len(d["y"])
    dev = len(d["t"])
    x = d["x"]
    h = d["h"]
    keep = torch.cat([torch.arange(n), torch.arange(n + dev, n + dev + 988)])
    X = x[keep].double()
    H = h[keep]
    u, k = torch.unique(d["y"], return_inverse=True)
    Y = F.one_hot(k).float()
    out = m.Emb(f)[u]
    logits = m.layers.norm(h[:n], g) @ out.T
    target = (
        Y
        - 0.12 * (logits.masked_fill(Y.bool(), -torch.inf) / 2).softmax(1)
        + 0.12 * (Y - ((logits / 2).softmax(1) - 1 / Y.shape[1]))
    )
    T = F.pad(target.double(), (0, 0, 0, len(X) - n))
    rho = 0.003 * float(X[:n].square().sum() / n)

    def solve(p):
        W = X / p.double()
        M = W @ X.T
        M.diagonal().add_(rho)
        return (torch.cholesky_solve(T, torch.linalg.cholesky(M)).T @ W).float()

    geom = torch.tensor(detail["half"])
    ell = torch.tensor(detail["r"]).clamp_min(2).log2()
    p = {
        ("group_" + key): wt(val).repeat_interleave(128)
        for key, val in [("half", geom), ("rank", ell), ("product", geom * ell)]
    }
    pc, raw = columns(X, H, F.pad(Y, (0, 0, 0, len(X) - n)))
    p.update(pc)
    B = {"uniform": b}
    assert (solve(torch.ones(3584)) - b).abs().max() < 1e-6
    for name, penalty in p.items():
        B[name] = solve(penalty)
        m.log("fit", name)
    # The unpenalized group selection from the reference pilot. Retain identical column indices in each protection arm.
    pilot = np.load("results/pilot.npz")
    ids = sorted(np.argsort(-(pilot["G"].mean(1) - pilot["F"].mean(1)))[:4].tolist())
    assert ids == [0, 1, 2, 3]
    guard = load(data.CACHE / "guard.pt")
    U = guard["x"][:, :512].contiguous()
    hh = guard["h"]
    zz = m.layers.norm(hh, g) @ out.T
    kv, rg = gram(U.reshape(64, 16, -1))
    kh, _ = gram(hh.reshape(64, 16, -1))
    ky, _ = gram(zz.reshape(64, 16, -1))
    hg = ((kv - kh).norm(dim=1) + (kh - ky).norm(dim=1) + (ky - kv).norm(dim=1)) * 0.5
    gp = {
        "guard_uniform": torch.ones(64),
        "guard_rank": wt(rg, -1),
        "guard_product": wt(hg * rg, -1),
        "guard_half": wt(hg, -1),
    }
    xx = X[:, :512]
    U = U.double()
    for name, w in gp.items():
        M = xx.T @ xx
        M.diagonal().add_(0.003 * xx[:n].square().sum() / n)
        M.add_(U.T @ ((4 * w.repeat_interleave(16)[:, None].double()) * U))
        r = torch.zeros_like(b)
        r[:, :512] = torch.cholesky_solve(xx.T @ T, torch.linalg.cholesky(M)).T.float()
        B[name] = r
    np.savez_compressed(
        D / "penalties.npz",
        group_h=geom,
        group_l=ell,
        guard_h=hg,
        guard_l=rg,
        dist_xh=raw[0],
        dist_xy=raw[1],
        half=raw[2],
        **p,
        **gp,
    )
    names = list(B)
    bs = torch.stack([r * (scale / m.norm(r, a)) for r in B.values()])
    assert max(abs(m.norm(q, a) - scale) for q in bs) < 1e-5
    m.log("fit complete", len(names), scale)
    e = m.matrix(f)
    P = m.reduced(g, a, e)
    tg = torch.cat([d["y"], d["t"]])
    N = len(tg)
    LL = []
    HH = []
    for i in range(0, N, 96):
        s = slice(i, min(i + 96, N))
        z = (h[s] * (1 + g)) @ e.T
        v = x[s] @ bs.transpose(1, 2)
        lo, hi = intervals(z, v, P, tg[s])
        LL.append(lo)
        HH.append(hi)
    lower = torch.cat(LL, 1).view(len(bs), -1, 5).amax(2).numpy()
    upper = torch.cat(HH, 1).view(len(bs), -1, 5).amin(2).numpy()
    grid = np.arange(20, 401) / 200.0
    ok = (grid[None, :, None] >= lower[:, None]) & (
        grid[None, :, None] <= upper[:, None]
    )
    tr = ok[:, :, :256].sum(2)
    dv = ok[:, :, 256:].sum(2)
    np.savez_compressed(
        D / "curves.npz",
        names=names,
        levels=grid,
        train=tr,
        dev=dv,
        lower=lower,
        upper=upper,
    )
    choices = {}
    for category, (left, right) in comparisons.items():
        i, j = names.index(left), names.index(right)
        small = np.minimum(tr[i], tr[j])
        for floor in (230, 205, 0):
            allowed = small >= floor
            if allowed.any():
                break
        k = np.lexsort(
            (grid, abs(dv[i] - dv[j]), -small, abs(tr[i] - tr[j]), ~allowed)
        )[0]
        choices[category] = float(grid[k])
        m.log(
            "match",
            category,
            choices[category],
            tr[[i, j], k].tolist(),
            dv[[i, j], k].tolist(),
        )
    family = {
        "A": ["guard_uniform", "guard_rank", "guard_product", "guard_half"],
        "B": ["uniform", "group_rank", "group_product", "group_half"],
        "C": ["uniform", "column_half", "column_xh", "column_xy", "column_shuffle"],
    }
    rows = []
    tensors = []
    seen = {}
    for name in ["A", "B", "C"]:
        for t in dict.fromkeys([choices[name], 0.84]):
            for arm in family[name]:
                i = names.index(arm)
                j = np.where(grid == t)[0][0]
                if (arm, t) not in seen:
                    seen[(arm, t)] = len(tensors)
                    tensors.append(bs[i] * t)
                q = seen[(arm, t)]
                rows.append(
                    {
                        "family": name,
                        "arm": arm,
                        "fit": q,
                        "scale": t,
                        "match": t == choices[name],
                        "train": int(tr[i, j]),
                        "dev": int(dv[i, j]),
                        "norm": m.norm(tensors[q], a),
                    }
                )
    (D / "plan.json").write_text(
        json.dumps(
            {"norm": scale, "choices": choices, "contrasts": comparisons, "rows": rows},
            indent=2,
        )
    )
    m.dump(D / "fit.pt", {"a": a, "bs": torch.stack(tensors)})
    m.log("locked", len(tensors))


if __name__ == "__main__":
    m.init()
    with torch.inference_mode():
        compute()
