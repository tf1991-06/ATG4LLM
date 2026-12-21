"""Independent verification with directly merged FP32 weights. Also measure KL from the original model."""

import math

import numpy as np
import torch

import layers
from aggregate import getpair
from directions import recipe
from engine import G, init, log, readkey
from fit import LAST, add
from make_states import readstate
from matched import matrix
from tasks import OUT, params, savecsv


def direct():
    data = np.load(OUT / "ptb_tokens.npz")
    names = data["names"].tolist()
    idx = ["base", "local"] + sum([getpair(k) for k in ["primary", "same_gain_equal", "230"]], [])
    nt = 4096
    holders = []
    for src in ["base", "plain"]:
        d = readstate("ptb_" + src)
        y = d["res"][:nt].clone()
        x = d["x"][:nt].clone()
        targets = d["t"][:nt].clone()
        del d
        f = params("plain_local") if src == "plain" else {}
        e = matrix(f)
        g = add(readkey(G), G, f)
        for label in idx[:1] if src == "base" else idx[1:]:
            D = add(readkey(LAST), LAST, f if label in ("base", "local") else recipe(label))
            holders.append(layers.norm(torch.addmm(y, x, D.T), g))
        if src == "base":
            e0 = e
    log("loaded", len(holders))
    records = []

    result = np.empty((len(idx), nt, 3), dtype=np.float64)
    for i in range(0, nt, 96):
        sl = slice(i, min(nt, i + 96))
        for k, (label, h) in enumerate(zip(idx, holders)):
            z = h[sl] @ (e0 if k == 0 else e).T
            top = z.argmax(1)
            # Explicit logsumexp avoids a low precision softmax reduction.
            z.sub_(z.logsumexp(1, keepdim=True))
            nll = -z.gather(1, targets[sl, None]).flatten()
            if k == 0:
                base = z.clone()
                prob = z.exp()
            z.neg_().add_(base).mul_(prob)
            kl = z.sum(1, dtype=torch.float64)
            result[k, sl, 0] = top.numpy()
            result[k, sl, 1] = nll.numpy()
            result[k, sl, 2] = kl.numpy()
            del z
        if i % 576 == 0:
            log("direct", i, nt)
    for k, label in enumerate(idx):
        id0 = names.index(label)
        delta = np.abs(result[k, :, 1] - data["loss"][id0, :nt])
        records.append(
            dict(
                model=label,
                top_diff=int((result[k, :, 0] != data["pred"][id0, :nt]).sum()),
                mean_abs_nll_diff=float(delta.mean()),
                max_abs_nll_diff=float(delta.max()),
                ppl=math.exp(result[k, :, 1].mean()),
                kl=float(result[k, :, 2].mean()),
            )
        )
        log(records[-1])
    np.savez_compressed(
        OUT / "ptb_direct.npz",
        names=idx,
        top=result[:, :, 0].astype("int32"),
        loss=result[:, :, 1],
        kl=result[:, :, 2],
    )
    savecsv(OUT / "ptb_direct.csv", records)


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        direct()
