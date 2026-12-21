"""Unrestricted greedy paths and full-vocabulary NLL with shared causal states."""

import json, sys
import numpy as np
import torch
from engine import H, OUT, L, D, init, log, loadlayer, prefix
from states import params, matrix, gain, load
from mblock import norm
from fit import add
from vocab import evaluate
from prepare import RESP


def assess(f, base):
    if base:
        a = torch.zeros(H, 6)
        bs = None
        parts = {k: ["base_" + k] for k in ["sst", "wiki", "news"]}
    else:
        spec = torch.load(OUT / "selected.pt", weights_only=True)
        a, bs = spec["a"], spec["bs"]
        parts = json.loads((OUT / "parts.json").read_text())
        parts = {"train": ["tr0", "tr1"], "dev": ["dev"], **parts}
    tag = "base_" if base else ""
    e = matrix(f)
    g = gain(f)
    p = (((1 + g) * a.T) @ e.T).contiguous()
    labels = torch.tensor(RESP)[:, 2]
    log("readout", e.shape, tag)
    for name, paths in parts.items():
        tops = []
        loss = []
        gold = []
        ids = []
        binary = []
        for part in paths:
            d = load(part)
            if base:
                v = torch.zeros(1, len(d["h"]), 6)
            elif "v" in d:
                v = d["v"]
            else:
                v = d["x"] @ bs.transpose(1, 2)
            y = d["y"]
            gold.append(y)
            ids.append(d["cluster"])
            for i in range(0, len(y), 320):
                sl = slice(i, i + 320)
                h = d["h"][sl]
                z = (h * (g + 1)) @ e.T
                vv = v[:, sl].contiguous()
                s = torch.rsqrt((h[None] + vv @ a.T).square().mean(-1) + 1e-6)
                top, nll = evaluate(z, vv, p, s, y[sl])
                tops.append(top)
                loss.append(nll)
                if name in ("train", "dev", "sst"):
                    binary.append(labels[(z[:, labels] + vv @ p[:, labels]).argmax(-1)])
                del h, z, s
            if len(paths) > 1:
                log("scores", part)
        top = torch.cat(tops, 1)
        nll = torch.cat(loss, 1)
        y = torch.cat(gold)
        assert nll.isfinite().all()
        res = dict(
            top=top.numpy(), nll=nll.numpy(), y=y.numpy(), idx=torch.cat(ids).numpy()
        )
        if binary:
            k = 7 if name == "sst" else 5
            ts = top.view(len(top), -1, k)
            gold = y.view(-1, k)
            pred = torch.cat(binary, 1)[:, 2::k]
            if k == 7:
                # Each of the two full continuation paths is scored once. An
                # off-tree token can never complete a correct five-token answer.
                col = torch.where(ts[:, :, 2] == labels[1], 5, 3)
                suffix = ts.gather(-1, torch.stack([col, col + 1], -1))
                ts = torch.cat([ts[:, :, :3], suffix], 2)
                on_branch = (
                    (ts[:, :, :, None] == torch.tensor(RESP).T)
                    .cumprod(dim=2)
                    .any(dim=3)
                )
                active = torch.cat(
                    [torch.ones_like(on_branch[:, :, :1]), on_branch[:, :, :-1]], 2
                )
                res["chosen"] = ts.masked_fill(~active, -1).numpy()
                res["valid"] = (
                    (ts[:, :, :, None] == torch.tensor(RESP).T).all(2).any(2).numpy()
                )
            ok = ts == gold[:, :5]
            res.update(
                em5=ok.all(-1).numpy(),
                em4=ok[:, :, :4].all(-1).numpy(),
                probe=(pred == gold[:, 2]).numpy(),
                probe_id=pred.numpy(),
            )
            log(
                name,
                "EM5",
                res["em5"].sum(1).tolist(),
                "binary",
                res["probe"].sum(1).tolist(),
            )
        else:
            log(
                name,
                "acc",
                (top == y).float().mean(1).tolist(),
                "NLL",
                nll.mean(1).tolist(),
            )
        np.savez_compressed(OUT / (tag + name + ".npz"), **res)
    if not base:
        verify(e, g, a, bs, f)


def verify(e, g, a, bs, f):
    # Verify explicit dense merging on a subset of the actual test states.
    d = load("sst0")
    a0 = d["sample_res"]
    x = d["sample_x"]
    w = add(loadlayer(L - 1)[D], prefix(L - 1) + D, f)
    max_diff = 0.0
    mismatch = 0
    for j, b in enumerate(bs):
        merged = torch.addmm(a0, x, (w + a @ b).T)
        calc = d["h"][: len(x)] + d["v"][j, : len(x)] @ a.T
        u = norm(merged, g) @ e.T
        r = norm(calc, g) @ e.T
        max_diff = max(max_diff, (u - r).abs().max().item())
        mismatch += int((u.argmax(1) != r.argmax(1)).sum())
    checks = {
        "positions": len(bs) * len(x),
        "mismatches": mismatch,
        "max_abs_logit_diff": max_diff,
    }
    cases = json.loads((OUT / "cases.json").read_text())
    for k in ["train", "dev"]:
        n = np.load(OUT / (k + ".npz"))["em5"].sum(1)
        checks[k + "_mismatches"] = sum(
            1 for c in cases if c[k] is not None and c[k] != int(n[c["fit"]])
        )
    log("verified", checks)
    (OUT / "verify.json").write_text(json.dumps(checks))


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        base = sys.argv[1] == "base"
        assess(params(base), base)
