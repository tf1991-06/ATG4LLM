"""Choose all arms without using any evaluation target. Grid endpoints inclusive."""

import json
import numpy as np
import torch
import torch.nn.functional as F
from engine import init, log, OUT, I, O
from fit import unit
from states import params, matrix, gain, embed, load
from mblock import norm
from directions import local_targets, price_blocks, solve
from threshold import intervals
from pilot import eval_pilot


def length(a, b):
    return float(
        ((a.double().T @ a.double()) * (b.double() @ b.double().T)).sum().sqrt()
    )


def joint():
    parts = [load(n) for n in ("tr0", "tr1", "dev", "aux")]
    return {
        key: torch.cat([p[key] for p in (parts if key != "y" else parts[:3])])
        for key in ["x", "h", "y"]
    }


def grams(u):
    v = u - u.mean(1, keepdim=True)
    q = v @ v.transpose(1, 2)
    r = q.diagonal(dim1=1, dim2=2).sum(1).square() / q.square().sum((1, 2)).clamp_min(
        1e-30
    )
    return unit(q.flatten(1)), r.clamp_min(2).log2()


def protection_weight(u, h, z):
    # Measure coherence of each 16-token control sequence, not test performance.
    a, r = grams(u.view(64, 16, -1))
    b, _ = grams(h.view(64, 16, -1))
    c, _ = grams(z.view(64, 16, -1))
    d = ((a - b).norm(dim=1) + (b - c).norm(dim=1) + (c - a).norm(dim=1)) * 0.5

    def wt(v):
        z = v.log()
        w = (-(z - z.mean()) / z.std().clamp_min(1e-6)).clamp(-1.5, 1.5).exp()
        return (w / w.mean()).repeat_interleave(16)

    return (
        dict(
            guard=torch.ones(len(h)),
            guard_rank=wt(r),
            guard_atg=wt(d * r),
            guard_geom=wt(d),
        ),
        d,
        r,
    )


def logit_data(x, h, bb, a, g):
    v = x @ bb.transpose(1, 2)
    s = torch.rsqrt((h[None, :, :] + v @ a.T).square().mean(-1) + 1e-6)
    return v, s


def plan():
    n = 512 * 5
    m = 192 * 5
    f = params()
    d = joint()
    x, h, y = d["x"], d["h"], d["y"]
    u, c = torch.unique(y[:n], return_inverse=True)
    Y = F.one_hot(c).float()
    g = gain(f)
    out = embed(O, u, f)
    a = (3 * unit(out).T).contiguous()
    target = local_targets(Y, norm(h[:n], g) @ out.T)
    xx = torch.cat([x[:n], x[n + m : n + m + 988]])
    assert len(x) == n + m + 1115 and len(xx) == n + 988
    base = solve(xx, target, torch.ones(I))
    scale = length(a, base)
    detail = price_blocks(x[2:n:5], h[2:n:5], Y[2:n:5])
    log("all-column norm", scale)

    def cols(ids):
        return (128 * torch.tensor(sorted(ids))[:, None] + torch.arange(128)).flatten()

    def refit(ids, level=1.0, prot=None, weights=None):
        idx = cols(ids)
        inp = xx[:, idx].double()
        M = inp.T @ inp
        M.diagonal().add_(0.003 * inp[:n].square().sum() / n)
        if prot is not None:
            M.add_(prot.double().T @ ((4 * weights[:, None].double()) * prot.double()))
        w = torch.zeros_like(base)
        w[:, idx] = torch.cholesky_solve(
            inp[:n].T @ target.double(), torch.linalg.cholesky(M)
        ).T.float()
        return w * (scale * level / length(a, w))

    bb = torch.stack(
        [torch.zeros_like(base)] + [refit([k], 0.5) for k in range(I // 128)]
    )
    e = matrix(f)
    p = (((1 + g) * a.T) @ e.T).contiguous()
    pos = torch.cat([torch.arange(n, n + m), torch.arange(len(x) - 127, len(x))])
    ty = torch.cat([y[n:], torch.full((127,), -1, dtype=torch.long)])
    vals = []
    for j in range(0, len(pos), 128):
        ix = pos[j : j + 128]
        z = (h[ix] * (1 + g)) @ e.T
        v, s = logit_data(x[ix], h[ix], bb, a, g)
        vals.append(eval_pilot(z, v, p, s, ty[j : j + 128]))
        del z, v, s
    vals = torch.cat(vals, 1)
    gains = (vals[:1, :m] - vals[1:, :m]).reshape(len(bb) - 1, -1, 5).mean(2).numpy()
    forg = vals[1:, m:].numpy()
    assert np.min(forg) > -1e-8 and np.isfinite(gains).all()
    np.savez(OUT / "pilot.npz", gains=gains, kl=forg, **detail)
    half = np.asarray(detail["half"])
    logrank = np.log2(np.maximum(2, np.asarray(detail["r"])))
    costs = dict(no=np.zeros_like(half), atg=half * logrank, rank=logrank, geom=half)

    def select(benefit):
        num = min(4, int((benefit > 0).sum()))
        assert num > 0
        return {
            k: np.argsort(-benefit / (1 + c / (np.median(c) if k != "no" else 1)))[
                :num
            ].tolist()
            for k, c in costs.items()
        }

    groups = select(gains.mean(1) - forg.mean(1))
    log("groups", groups)
    # Stability diagnostic, no tuning of the selected models.
    rng = np.random.default_rng(3511)
    bootstrap = []
    for _ in range(500):
        q = gains[:, rng.integers(0, 192, 192)].mean(1) - forg[
            :, rng.integers(0, 127, 127)
        ].mean(1)
        if max(q) > 0:
            bootstrap.append(select(q))
    arms = {k: refit(ids) for k, ids in groups.items()}
    guard = load("guard")
    U = guard["x"][:, cols(groups["no"])]
    weights, dist, rank = protection_weight(U, guard["h"], norm(guard["h"], g) @ out.T)
    for k, wt in weights.items():
        arms[k] = refit(groups["no"], 1.0, U, wt)
    np.savez(
        OUT / "guard_weights.npz",
        half=dist.numpy(),
        logrank=rank.numpy(),
        **{k: t.numpy() for k, t in weights.items()},
    )
    meta = {
        "groups": groups,
        "bootstrap": bootstrap,
        "norm": scale,
        "arms": list(arms),
        "cost_cv": float(half.std() / half.mean()),
    }
    (OUT / "groups.json").write_text(json.dumps(meta))
    names = list(arms)
    bs = torch.stack(list(arms.values()))
    l = []
    r = []
    for j in range(0, n + m, 256):
        ix = slice(j, min(j + 256, n + m))
        z = (h[ix] * (1 + g)) @ e.T
        v = x[ix] @ bs.transpose(1, 2)
        lo, hi = intervals(z, v * 8.0, p, y[ix])
        l.append(lo * 8.0)
        r.append(hi * 8.0)
        del z, v
    lo = torch.cat(l, 1).view(len(bs), -1, 5).amax(2).numpy()
    hi = torch.cat(r, 1).view(len(bs), -1, 5).amin(2).numpy()
    levels = np.arange(20, 3201) / 200.0
    grid = levels.astype("float32")[None, :, None]
    ok = (lo[:, None] <= grid) & (grid <= hi[:, None])
    tr = ok[:, :, :512].sum(2)
    dev = ok[:, :, 512:].sum(2)
    np.savez(OUT / "curve.npz", tr=tr, dev=dev, levels=levels, lo=lo, hi=hi, arms=names)
    log("peaks", tr.max(1).tolist(), "fixed 1.0", tr[:, 180].tolist())
    models = [torch.zeros_like(base)]
    cases = [dict(group="local", arm="local", fit=0, t=0.0, train=None, dev=None)]

    def record(group, k, i):
        w = bs[k] * float(levels[i])
        b = next((j for j, u in enumerate(models) if torch.equal(w, u)), None)
        if b is None:
            b = len(models)
            models.append(w)
        cases.append(
            dict(
                group=group,
                arm=names[k],
                fit=b,
                t=float(levels[i]),
                train=int(tr[k, i]),
                dev=int(dev[k, i]),
            )
        )

    # On 2B the earlier ceiling t=2 gave a maximum shared EM5 of 8/512.
    # Before test scoring, allow up to 16 when the old ceiling cannot match
    # >=80% training EM5. Keep strict ties separate from near-matches.
    log("old ceiling", tr[:, :381].max(1).tolist())
    level_at = {"classic": 180, "protect": 180}
    for u1, u2, label in [
        ("no", "atg", "classic"),
        ("guard", "guard_atg", "protect"),
        ("no", "guard", "rehearsal"),
    ]:
        k, j = names.index(u1), names.index(u2)
        for eq in (False, True):
            if label == "rehearsal" and eq:
                continue
            best = None
            for cap in (381, len(levels)):
                if eq:
                    ids = np.where(tr[k, :cap] == tr[j, :cap])[0]
                    if not len(ids):
                        continue
                    hi = tr[k, ids].max()
                    a1 = b1 = ids[tr[k, ids] == hi]
                else:
                    shared_counts = np.intersect1d(tr[k, :cap], tr[j, :cap])
                    if not len(shared_counts):
                        continue
                    hi = shared_counts.max()
                    a1 = np.where(tr[k, :cap] == hi)[0]
                    b1 = np.where(tr[j, :cap] == hi)[0]
                    a1, b1 = np.repeat(a1, len(b1)), np.tile(b1, len(a1))
                v = np.lexsort(
                    (a1, b1, a1 + b1, abs(a1 - b1), abs(dev[k, a1] - dev[j, b1]))
                )[0]
                best = (int(a1[v]), int(b1[v]))
                if hi >= 410:
                    break
            if eq and (best is None or tr[k, best[0]] < 410):
                # Same scale with minimum count gap in the high-accuracy region.
                # The result is labelled near, never reported as an exact match.
                ids = np.where(np.minimum(tr[k], tr[j]) >= 410)[0]
                if len(ids):
                    v = np.lexsort(
                        (
                            ids,
                            abs(dev[k, ids] - dev[j, ids]),
                            -np.minimum(tr[k, ids], tr[j, ids]),
                            abs(tr[k, ids] - tr[j, ids]),
                        )
                    )[0]
                    best = (int(ids[v]), int(ids[v]))
            if best is None:
                continue
            ai, bi = best
            key = label + ("_same" if eq else "_match")
            if eq:
                if tr[k, ai] != tr[j, bi]:
                    key = label + "_near"
                level_at[label] = ai
            record(key, k, ai)
            record(key, j, bi)
            log(key, cases[-2:])
    # Ablations at exactly the controlled scale for their corresponding pair.
    for k in range(len(names)):
        record("fixed", k, level_at["classic" if k < 4 else "protect"])
    # Common t=1 sensitivity. Exclude duplicate ablations at this secondary point.
    for name in ("no", "atg", "guard", "guard_atg"):
        record("unit", names.index(name), 180)
    (OUT / "cases.json").write_text(json.dumps(cases, indent=2))
    torch.save({"a": a, "bs": torch.stack(models)}, OUT / "selected.pt")
    log("selected", len(models))


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        plan()
