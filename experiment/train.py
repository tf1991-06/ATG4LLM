"""One common supervised causal pass, used by both ATG conditions."""

import json

import torch
from safetensors.torch import save_file

import fit
import layers
import localblocks
from engine import TYPES, E, G, init, loadlayer, log, pack, readkey
from fit import Trace
from tasks import OUT, groupset, ta

raw_whiten = fit.whiten


def grouped(x, lamb=0.08):
    if len(x) == 1280:
        return torch.cat([raw_whiten(b, lamb) for b in x.split(160)])
    return raw_whiten(x, lamb)


def local_sst():
    fit.whiten = grouped
    seq, y = ta()
    yy = groupset()["train"][1]
    order = torch.stack([torch.where(yy == a)[0] for a in [0, 1]], 1).flatten()
    ids, depth, groups, _, idx = pack([seq[j] for j in order])
    log("positions", len(ids))
    tr = Trace(idx, 5, y.view(-1, 5)[order].flatten())
    x = readkey(E, ids)
    for i, typ in enumerate(TYPES):
        t = loadlayer(i)
        tr.layer(i, t)
        x = localblocks.block(x, t, groups, depth, typ, tr)
        tr.layer(i, {})
        del t
        if i % 3 == 2:
            log("local", i)
    tr.layer(24, {})
    tr.balance("norm.weight", x)
    tr.embedding(layers.norm(x[tr.pos], readkey(G)))
    save_file(
        {k: v.contiguous().clone() for k, v in tr.f.items()}, str(OUT / "plain_local.safetensors")
    )
    (OUT / "plain_local.json").write_text(json.dumps(tr.log))
    log("plain", len(tr.f), float(tr.f[E + "|b"].norm()))


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        local_sst()
