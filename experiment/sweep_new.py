"""Secondary sensitivity analysis. All matching nonzero training scores at identical gain."""

import math

import numpy as np
import torch

from engine import init, log
from eval_new import build
from make_states import readstate
from matched import readjson
from tasks import OUT, savecsv
from vocab import evaluate


def run():
    curves = np.load(OUT / "training_curve.npz")
    a, b = readjson("groups.json")["cases"][0]["fit"]
    t0, t1 = curves["train"][[a, b]]
    match = np.where((t0 == t1) & (t0 > 0))[0]
    dirs = readstate("directions")
    cfg = build()
    packed = [(f, j) for j in match for f in (a, b)]
    cfg["bs"] = torch.stack([dirs["bs"][f] * float(curves["levels"][j]) for f, j in packed])
    cfg["names"] = [f"{f}_{j}" for f, j in packed]
    d = readstate("ptb_plain")
    # Same primary unseen subset as the predeclared comparison.
    nd = 4096
    xx = d["x"][:nd]
    h = torch.addmm(d["res"][:nd], xx, cfg["D"].T)
    y = d["t"][:nd]
    a1 = cfg["a"]
    tops = []
    loss = []
    for i in range(0, nd, 128):
        sl = slice(i, i + 128)
        z = (h[sl] * (cfg["g"] + 1)) @ cfg["e"].T
        v = xx[sl] @ cfg["bs"].transpose(1, 2)
        scale = torch.rsqrt((h[sl] + v @ a1.T).square().mean(-1) + 1e-6)
        top, nll = evaluate(z, v, cfg["p"], scale, y[sl])
        tops.append(top)
        loss.append(nll)
        if i % 512 == 0:
            log("sweep", i, len(packed))
    top = torch.cat(tops, 1).numpy()
    nll = torch.cat(loss, 1).numpy()
    np.savez_compressed(OUT / "sweep_tokens.npz", pairs=packed, top=top, nll=nll)
    ref = np.load(OUT / "ptb_tokens.npz")["pred"][0, :nd]
    rows = []
    for i, j in enumerate(match):
        item = dict(
            level=float(curves["levels"][j]),
            norm=float(curves["levels"][j] * readjson("groups.json")["scale"]),
            train=int(t0[j]),
        )
        for k, idx in enumerate((a, b)):
            item[f"dev{k}"] = int(curves["dev"][idx, j])
            item[f"ppl{k}"] = math.exp(nll[2 * i + k].mean(dtype=np.float64))
            item[f"ret{k}"] = np.mean(top[2 * i + k] == ref) * 100
            item[f"acc{k}"] = np.mean(top[2 * i + k] == y.numpy()) * 100
        rows.append(item)
    savecsv(OUT / "matched_sweep.csv", rows)
    log("sweep done", len(rows))


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        run()
