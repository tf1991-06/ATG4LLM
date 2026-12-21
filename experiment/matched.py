"""Forward-only paired score, restricted re-fit, and exact training-accuracy matching."""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

import layers
from data import dec, enc
from decode_cached import generate
from directions import local_targets, price_blocks, recipe, solve, write_recipe
from engine import TYPES, E, G, init, loadlayer, log, pack, readkey
from fit import LAST, Emb, Weights, add, unit
from make_states import STATE, collect, dump, readstate
from shared import hidden, prefill, prepare, project, projection
from tasks import OUT, RESP, batchsets, groupset, params, savecsv, ta

__all__ = [
    "E",
    "Emb",
    "F",
    "G",
    "LAST",
    "OUT",
    "RESP",
    "STATE",
    "TYPES",
    "Weights",
    "add",
    "batchsets",
    "calibrate",
    "choose",
    "collect",
    "dec",
    "dump",
    "enc",
    "gain_kl",
    "generate",
    "groupset",
    "hidden",
    "init",
    "json",
    "layers",
    "loadlayer",
    "local_targets",
    "log",
    "matrix",
    "norm",
    "pack",
    "params",
    "prefill",
    "prepare",
    "prepared",
    "price_blocks",
    "project",
    "projection",
    "readjson",
    "readkey",
    "readstate",
    "recipe",
    "reduced",
    "savecsv",
    "savejson",
    "score",
    "solve",
    "sys",
    "ta",
    "torch",
    "unit",
    "write_recipe",
]



def matrix(f):
    e = torch.empty(248320, 1024)
    for j in range(0, len(e), 8192):
        sl = slice(j, j + 8192)
        e[sl] = Emb(f)[sl]
    return e


def norm(b, a):
    return float(((a.double().T @ a.double()) * (b.double() @ b.double().T)).sum().sqrt())


def savejson(file, r):
    (OUT / file).write_text(json.dumps(r, ensure_ascii=False, indent=1))


def readjson(file):
    return json.loads((OUT / file).read_text())


def prepared():
    f = params("plain_local")
    d = torch.load(OUT / "plain_cache.pt", weights_only=True)
    h, x = d["h"], d["x"]
    y = d["y"]
    n = len(y)
    m = len(d["t"])
    u, c = torch.unique(y, return_inverse=True)
    Y = F.one_hot(c).float()
    g = add(readkey(G), G, f)
    out = Emb(f)[u]
    a = (3 * unit(out).T).contiguous()
    target = local_targets(Y, layers.norm(h[:n], g) @ out.T)
    xx = torch.cat([x[:n], x[n + m : n + m + 988]], dim=0)
    assert len(xx) == 2268
    b = solve(xx, target, torch.ones(3584))
    scale = norm(b, a)

    def refit(groups, level=1.0):
        idx = (torch.tensor(sorted(groups))[:, None] * 128 + torch.arange(128)).flatten()
        inp = xx[:, idx].double()
        M = inp.T @ inp
        M.diagonal().add_(0.003 * inp[:n].square().sum() / n)
        w = torch.zeros_like(b)
        w[:, idx] = torch.cholesky_solve(
            inp[:n].T @ target.double(), torch.linalg.cholesky(M)
        ).T.float()
        return w * (scale * level / norm(w, a))

    detail = price_blocks(x[2:n:5], h[2:n:5], Y[2:n:5])
    return f, d, g, a, b, scale, refit, detail


def reduced(g, a, e):
    return (((1 + g) * a.T) @ e.T).contiguous()


def gain_kl(d, a, bb, e, g):
    # z(h+Ab)=(z(h) + bA' diag(1+g) E') / rms(h+Ab). z here omits RMS.
    # Every 248,320-way score is evaluated, with no sampled-softmax approximation.
    n, m = len(d["y"]), len(d["t"])
    pos = torch.cat([torch.arange(n, n + m), torch.arange(len(d["x"]) - 127, len(d["x"]))])
    x, h = d["x"][pos], d["h"][pos]
    P = reduced(g, a, e)
    out = torch.empty((len(bb), len(x)), dtype=torch.float64)
    for start, stop in [(0, m), (m, len(x))]:
        for i in range(start, stop, 80):
            j = min(i + 80, stop)
            z0 = (h[i:j] * (g + 1)) @ e.T
            s0 = torch.rsqrt(h[i:j].square().mean(1, keepdim=True) + 1e-6)
            lp = (z0 * s0).log_softmax(-1)
            if start == 0:
                tgt = d["t"][i:j, None]
                base = lp.gather(1, tgt).flatten()
            else:
                prob = lp.exp()
            v = x[i:j] @ bb.transpose(1, 2)
            scales = torch.rsqrt((h[i:j] + v @ a.T).square().mean(-1, keepdim=True) + 1e-6)
            for k in range(len(bb)):
                z = torch.addmm(z0, v[k], P)
                z.mul_(scales[k])
                if start == 0:
                    out[k, i:j] = z.gather(1, tgt).flatten() - z.logsumexp(1) - base
                else:
                    q = z.log_softmax(1)
                    out[k, i:j] = ((lp - q) * prob).sum(1, dtype=torch.float64)
            del v, z0, z, lp
            log("G F", j, len(x))
    return out[:, :m].view(len(bb), 128, 5).mean(2), out[:, m:]


def score():
    f, d, g, a, b, scale, refit, detail = prepared()
    log("refit", scale)
    bb = torch.stack([refit([k], 0.5) for k in range(28)])
    e = matrix(f)
    Gains, Forg = gain_kl(d, a, bb, e, g)
    assert torch.isfinite(Gains).all() and Forg.min() > -1e-5
    np.savez(OUT / "pilot.npz", G=Gains.numpy(), F=Forg.numpy())
    c = np.asarray(detail["cost"])
    cn = c / np.median(c)
    cases = []
    ranks = []
    sets = {}
    allB = []
    for seed in [0, 3511, 3512, 3513, 3514, 3515]:
        rng = np.random.default_rng(seed)
        dev = np.arange(128) if not seed else rng.choice(128, 64, replace=False)
        prot = np.arange(127) if not seed else rng.choice(127, 64, replace=False)
        gain = Gains[:, dev].mean(1).numpy()
        kl = Forg[:, prot].mean(1).numpy()
        benefit = gain - kl
        score0 = benefit
        score1 = benefit / (1 + cn)
        budget = min(4, int((benefit > 0).sum()))
        assert budget > 0
        case = dict(seed=seed, fit=[], which=[], dev=dev.tolist(), protect=prot.tolist())
        for scores in (score0, score1):
            ids = np.argsort(-scores)[:budget].tolist()
            key = tuple(sorted(ids))
            if key not in sets:
                sets[key] = len(allB)
                allB.append(refit(ids))
            case["fit"].append(sets[key])
            case["which"].append(ids)
        cases.append(case)
        log("choice", seed, case["which"])
        for k in range(28):
            ranks.append(
                dict(
                    seed=seed,
                    group=k,
                    half=detail["half"][k],
                    r=detail["r"][k],
                    cost=c[k],
                    normalized=cn[k],
                    G=gain[k],
                    F=kl[k],
                    score0=score0[k],
                    score1=score1[k],
                    off=int(k in case["which"][0]),
                    on=int(k in case["which"][1]),
                )
            )
    savecsv(OUT / "group_scores.csv", ranks)
    savejson(
        "groups.json", dict(scale=scale, median=float(np.median(c)), cases=cases, groups=list(sets))
    )
    dump(STATE / "directions.pt", dict(a=a, bs=torch.stack(allB)))
    log("directions", len(allB))


def choose(tr, dev, levels, criterion, sd):
    # All 256 training items enter the accuracy match. The development set breaks ties.
    i, j = np.where(tr[0, :, None] == tr[1, None, :])
    if criterion == "same_gain":
        return [int(np.argmin(abs(levels - 1)))] * 2
    if criterion == "same_gain_equal":
        ix = i == j
        i = i[ix]
        j = j[ix]
        if not len(i):
            return None
    if not len(i):
        return None
    devgap = abs(dev[0, i] - dev[1, j])
    value = tr[0, i]
    goal = 256 if criterion in ("primary", "same_gain_equal") else int(criterion)
    rank = np.lexsort((i, j, i + j, abs(i - j), devgap, abs(value - goal)))
    k = rank[0]
    return [int(i[k]), int(j[k])]


def calibrate():
    from threshold import intervals

    f, d, g, a, _, scale, refit, _ = prepared()
    info = readjson("groups.json")
    bs = readstate("directions")["bs"]
    e = matrix(f)
    p = reduced(g, a, e)
    h = d["h"][:1920]
    x = d["x"][:1920]
    tg = torch.cat([d["y"], d["t"]])
    v = x @ bs.transpose(1, 2)
    lows = []
    highs = []
    for i in range(0, len(h), 96):
        ids = slice(i, i + 96)
        z = (h[ids] * (1 + g)) @ e.T
        lo, hi = intervals(z, v[:, ids], p, tg[ids])
        lows.append(lo)
        highs.append(hi)
        if i % 384 == 0:
            log("intervals", i)
    lo = torch.cat(lows, 1).view(len(bs), -1, 5).amax(2).numpy()
    hi = torch.cat(highs, 1).view(len(bs), -1, 5).amin(2).numpy()
    levels = np.arange(20, 401) / 200.0
    # Kernel outputs inclusive float32 endpoints, already corrected for ties.
    grid = levels.astype(np.float32)[None, :, None]
    ok = (grid >= lo[:, None]) & (grid <= hi[:, None])
    tr = ok[:, :, :256].sum(-1)
    np.savez(
        OUT / "training_curve.npz",
        levels=levels,
        train=tr,
        dev=ok[:, :, 256:].sum(-1),
        lo=lo,
        hi=hi,
    )
    plan = []
    models = {}
    for case in info["cases"]:
        sd = case["seed"]
        fit = case["fit"]
        dev = ok[fit, :, 256:][:, :, case["dev"]].sum(-1)
        log("matching", sd, "maxima", tr[fit].max(axis=1).tolist())
        for criterion in (
            ["primary", "230", "243", "same_gain", "same_gain_equal"] if not sd else ["primary"]
        ):
            pick = choose(tr[fit], dev, levels, criterion, sd)
            if pick is None:
                if criterion == "primary":
                    raise RuntimeError("no common accuracy")
                continue
            for alpha, (fid, j) in enumerate(zip(fit, pick)):
                scalej = float(levels[j])
                label = f"w{fid:02d}_{round(200 * scalej):03d}"
                if label not in models:
                    models[label] = dict(fit=fid, level=scalej)
                    write_recipe(label, (a, bs[fid] * scalej))
                plan.append(
                    dict(
                        seed=sd,
                        criterion=criterion,
                        alpha=alpha,
                        model=label,
                        level=scalej,
                        norm=scalej * scale,
                        train=int(tr[fid, j]),
                        dev_selected=int(dev[alpha, j]),
                        dev_total=len(case["dev"]),
                        dev_all=int(ok[fid, j, 256:].sum()),
                        groups=" ".join(map(str, case["which"][alpha])),
                    )
                )
        log(
            "paired",
            sd,
            [
                (p["criterion"], p["alpha"], p["train"], p["dev_all"], p["level"])
                for p in plan
                if p["seed"] == sd
            ],
        )
    savecsv(OUT / "comparison_plan.csv", plan)
    savejson("models.json", models)
    log("models", len(models))


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        if sys.argv[1] == "score":
            score()
        else:
            calibrate()
