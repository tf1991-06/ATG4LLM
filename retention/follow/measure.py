import json
import sys

import numpy as np
import torch
from design import D, data, load, m
from tasks import RESP
from vocab import evaluate


def evaluator(folder=D):
    diff = load(folder / "fit.pt")
    a = diff["a"]
    bs = diff["bs"]
    common = m.params("plain_local")
    e = m.matrix(common)
    g = m.add(m.readkey(m.G), m.G, common)
    L = m.add(m.readkey(m.LAST), m.LAST, common)
    p = m.reduced(g, a, e)

    def evaluate_data(obj, target, where):
        x = obj["x"].reshape(-1, 3584)[: len(target)]
        res = obj["res"].reshape(-1, 1024)[: len(target)]
        top = []
        loss = []
        audit = []
        # The simple vmap uses a common base dot product and per-condition six-dimensional updates.
        for i in range(0, len(x), 128):
            s = slice(i, i + 128)
            h = torch.addmm(res[s], x[s], L.T)
            z = (h * (1 + g)) @ e.T
            v = x[s] @ bs.transpose(1, 2)
            scale = torch.rsqrt((h + v @ a.T).square().mean(-1) + 1e-6)
            pred, ls = evaluate(z, v, p, scale, target[s])
            if i == 0:
                for j in range(len(bs)):
                    # Recompute the first 8 rows directly after merging each update.
                    comb = L + a @ bs[j]
                    q = m.layers.norm(torch.addmm(res[:8], x[:8], comb.T), g) @ e.T
                    ref = torch.nn.functional.cross_entropy(
                        q, target[:8], reduction="none"
                    )
                    audit.append(
                        (
                            int((q.argmax(1) != pred[j, :8]).sum()),
                            float((ref - ls[j, :8]).abs().max()),
                        )
                    )
            top.append(pred)
            loss.append(ls)
            if i % 2048 == 0:
                m.log("vocab", where, i, "/", len(x), len(bs))
        pred = torch.cat(top, 1)
        loss = torch.cat(loss, 1)
        assert torch.isfinite(loss).all()
        m.log("max errors", where, np.max(audit, axis=0))
        np.savez_compressed(
            folder / (where + ".npz"),
            top=pred.numpy(),
            nll=loss.numpy(),
            audit=audit,
            target=target.numpy(),
        )
        return pred

    return evaluate_data


def measure(
    folder=D, domains=("news", "wiki", "ptb"), cache=data.CACHE, at_fixed_t=False
):
    ev = evaluator(folder)
    plan = json.loads((folder / "plan.json").read_text())
    d = load("results/plain_cache.pt")
    t = torch.cat([d["y"], d["t"]])
    tr = ev(d, t, "cal")
    hit = (tr == t).view(len(tr), -1, 5).all(2)
    for r in plan["rows"]:
        i = r["fit"]
        if at_fixed_t:
            r["train"] = int(hit[i, :256].sum())
            r["dev"] = int(hit[i, 256:].sum())
        assert (int(hit[i, :256].sum()), int(hit[i, 256:].sum())) == (
            r["train"],
            r["dev"],
        ), r
    if at_fixed_t:
        count = plan.get("n_check", 2)
        assert [(r["train"], r["dev"]) for r in plan["rows"][:count]] == [
            tuple(plan.get("original_counts", [241, 114]))
        ] * count
        (folder / "plan.json").write_text(json.dumps(plan, indent=2))
    del d
    s = m.readstate("test")
    labels = s["label"]
    refs = torch.tensor(RESP)
    tt = refs[labels]
    target = torch.cat(
        [tt[:, :3], refs[0, 3:].expand(len(tt), 2), refs[1, 3:].expand(len(tt), 2)], 1
    )
    top = ev(s, target.flatten(), "sst").view(len(tr), -1, 7)
    pick = (top[:, :, 2] == refs[1, 2]).long()
    tail = top.gather(2, 3 + 2 * pick[:, :, None] + torch.arange(2))
    pred = torch.cat([top[:, :, :3], tail], 2)
    legal = (pred == refs[pick]).all(2)
    np.savez_compressed(
        folder / "em5.npz",
        tokens=pred,
        legal=legal,
        labels=labels,
        em=(pred == tt).all(2),
        answers=refs,
    )
    del s
    for name in domains:
        d = load(cache / ("plain" + name + ".pt"))
        ev(d, d["t"], name)
        del d


def base(folder=D, domains=("news", "wiki", "ptb"), cache=data.CACHE):
    for name in domains:
        r = load(cache / ("base" + name + ".pt"))
        ref = np.load(folder / (name + ".npz"))
        assert np.array_equal(ref["target"], r["t"])
        assert not set(np.load(folder / (name + "_indices.npz"))["hash17"]) & set(
            np.load(D / "guard_sha.npy")
        )
        np.savez_compressed(folder / (name + "_orig.npz"), top=r["p"], nll=r["l"])


if __name__ == "__main__":
    m.init()
    with torch.inference_mode():
        if sys.argv[1] == "base":
            base()
        else:
            measure()
