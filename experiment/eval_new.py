"""All test evaluations use a fixed plan from matched.py. Teacher prefixes verify exact match."""

import csv
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

import layers
from data import dec
from decode_cached import generate
from directions import recipe
from engine import E, G, init, log, readkey
from fit import LAST, add
from make_states import readstate
from matched import matrix, readjson, reduced, savejson
from shared import hidden, project
from tasks import OUT, RESP, groupset, mainweights, params, savecsv


def models():
    return list(readjson("models.json"))


def chosen():
    return list(csv.DictReader((OUT / "comparison_plan.csv").open(encoding="utf-8-sig")))


def primary():
    return [q["model"] for q in chosen() if q["criterion"] == "primary" and q["seed"] == "0"]


def build():
    f = params("plain_local")
    names = models()
    fs = [params(tag + "_D") for tag in names]
    a = fs[0]["read|a"]
    assert all(torch.equal(a, w["read|a"]) for w in fs)
    bs = torch.stack([torch.zeros_like(fs[0]["read|b"])] + [w["read|b"] for w in fs])
    e = matrix(f)
    g = add(readkey(G), G, f)
    return dict(
        e=e,
        g=g,
        D=add(readkey(LAST), LAST, f),
        a=a,
        bs=bs,
        p=reduced(g, a, e),
        names=["local"] + names,
    )


def both(w, d, tt):
    from vocab import evaluate

    x = d["x"].reshape(-1, 3584)
    y = d["res"].reshape(-1, 1024)
    h = torch.addmm(y, x, w["D"].T)
    v = x @ w["bs"].transpose(1, 2)
    terms = v @ w["a"].T
    dr = terms.norm(dim=2)
    scales = torch.rsqrt((h + terms).square().mean(-1) + 1e-6)
    del terms
    tops = []
    losses = []
    diff = []
    for i in range(0, len(h), 128):
        sl = slice(i, i + 128)
        z = (h[sl] * (1 + w["g"])) @ w["e"].T
        pred, loss = evaluate(z, v[:, sl], w["p"], scales[:, sl], tt[sl])
        assert torch.isfinite(loss).all()
        if i == 0:
            for key in set(primary()):
                k = w["names"].index(key)
                actual = add(readkey(LAST), LAST, recipe(key))
                logits = layers.norm(torch.addmm(y[sl], x[sl], actual.T), w["g"]) @ w["e"].T
                exact = logits.argmax(1)
                ref = F.cross_entropy(logits, tt[sl], reduction="none")
                diff.append([int((exact != pred[k]).sum()), float((ref - loss[k]).abs().max())])
                del logits
        tops.append(pred)
        losses.append(loss)
        del z
        if i % 1024 == 0:
            log("vocab", i, len(h), len(w["names"]))
    log("reference check (different top, max NLL difference)", diff)
    return torch.cat(tops, 1), torch.cat(losses, 1), dr, diff


def ptb():
    base = readstate("ptb_base")
    y = base["res"]
    x = base["x"]
    t = base["t"]
    d0 = readkey(LAST)
    e0 = matrix({})
    h = layers.norm(torch.addmm(y, x, d0.T), readkey(G))
    top0, loss0 = project({E: e0}, h, t, chunk=1024)
    del e0, y, x, h
    log("base", len(t), float(loss0[4096:].mean().exp()))
    q = readstate("ptb_plain")
    assert q["row"] == base["row"] and torch.equal(t, q["t"])
    w = build()
    top, loss, dr, diff = both(w, q, t)
    diff_dict = {"verification": diff}
    allrows = []
    for k, name in enumerate(["base"] + w["names"]):
        pred, l, shift = (
            (top0, loss0, torch.zeros_like(loss0))
            if not k
            else (top[k - 1], loss[k - 1], dr[k - 1])
        )
        for j, row in enumerate(q["row"]):
            sl = slice(j * 16, j * 16 + 16)
            allrows.append(
                dict(
                    model=name,
                    part="new" if j < 256 else "previous",
                    row=row,
                    nll=float(l[sl].double().mean()),
                    retention=float((pred[sl] == top0[sl]).float().mean()),
                    correct=float((pred[sl] == t[sl]).float().mean()),
                    vs_local=float((pred[sl] == top[0, sl]).float().mean()),
                    shift2=float(shift[sl].square().mean()),
                )
            )
    savecsv(OUT / "ptb_rows.csv", allrows)
    np.savez_compressed(
        OUT / "ptb_tokens.npz",
        names=["base"] + w["names"],
        rows=q["row"],
        pred=torch.cat([top0[None], top]).numpy(),
        loss=torch.cat([loss0[None], loss]).numpy(),
        correct=t.numpy(),
    )
    savejson("ptb_check.json", diff_dict)
    log("PTB done")


def train_score(w):
    d = torch.load(OUT / "plain_cache.pt", weights_only=True)
    tt = torch.cat([d["y"], d["t"]])
    n = len(tt)
    pred, loss, _, diff = both(w, dict(res=d["res"][:n], x=d["x"][:n]), tt)
    savejson("train_check.json", dict(verification=diff))
    res = []
    for name, p, l in zip(w["names"], pred, loss):
        flag = (p == tt).view(-1, 5).all(-1)
        item = dict(
            model=name,
            train=int(flag[:256].sum()),
            dev=int(flag[256:].sum()),
            train_nll=float(l[:1280].mean()),
            dev_nll=float(l[1280:].mean()),
        )
        log(item)
        res.append(item)
    savecsv(OUT / "train_scores.csv", res)
    np.savez_compressed(
        OUT / "train_dev.npz",
        names=w["names"],
        pred=pred.numpy(),
        loss=loss.numpy(),
        targets=tt.numpy(),
    )
    for r in chosen():
        q = next(it for it in res if it["model"] == r["model"])
        assert q["train"] == int(r["train"]) and q["dev"] == int(r["dev_all"]), (q, r)


def sst():
    w = build()
    train_score(w)
    data = readstate("test")
    labels = data["label"]
    refs = torch.tensor(RESP)
    tt = refs[labels]
    # First 3 positions share a path. Two possible branches, each for the period and stop token.
    dummy = torch.cat(
        [tt[:, :3], refs[0, 3:].expand(len(tt), 2), refs[1, 3:].expand(len(tt), 2)], 1
    )
    top, loss, _, diff = both(w, data, dummy.flatten())
    summaries = []
    cases = []
    for q, name in enumerate(w["names"]):
        p = top[q].view(-1, 7)
        l = loss[q].view(-1, 7)
        pick = (p[:, 2] == refs[1, 2]).long()
        j = torch.arange(len(tt))[:, None]
        tail = 3 + 2 * pick[:, None] + torch.arange(2)
        scores = torch.cat([p[:, :3], p[j, tail]], 1)
        # Exact match follows the gold path iff all unrestricted argmax predictions agree.
        exact = (scores == tt).all(1)
        legal = (scores[:, :4] == refs[pick, :4]).all(1)
        ll = torch.cat([l[:, :3], l[j, 3 + 2 * labels[:, None] + torch.arange(2)]], 1)
        assert not (exact & ~legal).any()
        item = dict(
            model=name,
            match=int(exact.sum()),
            legal=int(legal.sum()),
            nll=float(ll.mean()),
            negative=int(exact[labels == 0].sum()),
            positive=int(exact[labels == 1].sum()),
        )
        summaries.append(item)
        log("SST", item)
        for i, (out, hit, ok) in enumerate(zip(scores.tolist(), exact.tolist(), legal.tolist())):
            cases.append(
                dict(
                    model=name,
                    id=i,
                    gold=int(labels[i]),
                    hit=int(hit),
                    template=int(ok),
                    nll=float(ll[i].mean()),
                    ids=" ".join(map(str, out)) if ok else "",
                    text=dec(out) if ok else "",
                )
            )
    savecsv(OUT / "sst_summary.csv", summaries)
    savecsv(OUT / "sst_cases.csv", cases)
    savejson("sst_check.json", dict(verification=diff))


def confirm():
    # Direct FP32 verification with original, fully merged matrices. Free-generation samples.
    if os.environ.get("FAST_DELTA") == "1":
        import fast

        fast.install()
    w = mainweights(params("plain_local"))
    seq, lab = groupset()["test"]
    sst_rows = list(csv.DictReader((OUT / "sst_cases.csv").open(encoding="utf-8-sig")))
    train = torch.load(OUT / "plain_cache.pt", weights_only=True)
    p = np.load(OUT / "train_dev.npz")
    report = []
    toks = []
    selected = [
        r["model"]
        for r in chosen()
        if r["seed"] == "0" and r["criterion"] in ("primary", "230", "same_gain_equal")
    ]
    for tag in dict.fromkeys(selected):
        w[LAST] = add(readkey(LAST), LAST, recipe(tag))
        idx = p["names"].tolist().index(tag)
        rec = [r for r in sst_rows if r["model"] == tag]
        h = hidden(w, train["res"][:1920], train["x"][:1920], w[LAST])
        top, _ = project(w, h)
        expected = torch.tensor(p["pred"][idx])
        same = int((top == expected).sum())
        direct = (top == torch.tensor(p["targets"])).view(-1, 5).all(1)
        assert int(direct[:256].sum()) == int(
            next(r for r in chosen() if r["model"] == tag)["train"]
        )
        log("merged", tag, same, len(top))
        ids = sorted(
            set(range(0, 872, 22)) | {i for i, r in enumerate(rec) if not int(r["template"])}
        )
        hit = 0
        for ix in range(0, len(ids), 40):
            subset = ids[ix : ix + 40]
            pp = generate(w, [seq[i] for i in subset], steps=5)
            for j, v in zip(subset, pp.tolist()):
                ok = v == RESP[int(lab[j])]
                equal = int(ok) == int(rec[j]["hit"])
                if rec[j]["ids"]:
                    equal = equal and rec[j]["ids"] == " ".join(map(str, v))
                hit += int(equal)
                toks.append(
                    dict(
                        model=tag,
                        id=j,
                        hit=int(ok),
                        gold=int(lab[j]),
                        prediction=dec(v),
                        ids=" ".join(map(str, v)),
                    )
                )
        report.append(
            dict(
                model=tag,
                train=int(direct[:256].sum()),
                dev=int(direct[256:].sum()),
                same_top=same,
                positions=len(top),
                generated=len(ids),
                same=hit,
            )
        )
        log("free", report[-1])
        savecsv(OUT / "generated_partial.csv", toks)
        savejson("merged_partial.json", report)
        assert hit == len(ids)
    savecsv(OUT / "generated.csv", toks)
    savejson("merged_check.json", report)


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        {"sst": sst, "ptb": ptb, "confirm": confirm}[sys.argv[1]]()
