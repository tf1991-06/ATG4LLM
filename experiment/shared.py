"""Reuse exactly identical prefix states across conditions with the same input and residual tensors through the final MLP."""

import os

import torch
import torch.nn.functional as F

import decode_cached as decmod
import layers
from directions import recipe
from engine import TYPES, E, G, log, pack, readkey
from fit import LAST, Emb, Weights, add
from tasks import mainweights, params


class Stream(Weights):
    def __init__(self, f):
        super().__init__(f)
        self.last = None
        self.e = torch.empty(248320, 1024)
        for i in range(0, 248320, 8192):
            sl = slice(i, i + 8192)
            self.e[sl] = Emb(f)[sl]

    def __getitem__(self, k):
        if k == E:
            return self.e
        if k == LAST and self.last is not None:
            return self.last
        return super().__getitem__(k)

    def __setitem__(self, k, t):
        assert k == LAST
        self.last = t

    def __len__(self):
        return 320


def prepare(src):
    if os.getenv("FAST_DELTA", "0") == "1":
        import fast

        fast.install()
    f = params(src + "_local") if src != "base" else {}
    w = Stream(f) if os.getenv("STREAM") == "1" else mainweights(f)
    log("materialized", src, len(w))
    return w


def projection(src, tag):
    if tag == src + "_local":
        return add(readkey(LAST), LAST, params(src + "_local"))
    return add(readkey(LAST), LAST, recipe(tag))


def prefill(w, seq, choose):
    ids, depth, groups, _, idx = pack(seq)
    sel = torch.tensor([idx[i][j] for i, j in choose])
    x = w[E][ids]
    for i, typ in enumerate(TYPES):
        get = decmod._layer(w, i)
        aa = layers.norm(x, get("input_layernorm.weight"))
        if typ == "linear_attention":
            if os.getenv("FAST_DELTA", "0") == "1":
                import fast

                y = fast._linear(aa, get, groups, 0, None, None)[0]
            else:
                y = decmod._linear(aa, get, groups, 0, None, None)[0]
        else:
            y = decmod._full(aa, get, decmod._rope(depth), groups, 0)[0]
        del aa
        y.add_(x)
        if i == 23:
            y = y[sel]
            z = layers.norm(y, get("post_attention_layernorm.weight"))
            m = F.silu(F.linear(z, get("mlp.gate_proj.weight")), inplace=True)
            m.mul_(F.linear(z, get("mlp.up_proj.weight")))
            return y, m
        x = decmod._mlp(y, get)
        del y


def hidden(w, y, m, D):
    return layers.norm(torch.addmm(y, m, D.T), w[G])


def project(w, h, targets=None, chunk=1536):
    p = []
    loss = []
    for j in range(0, len(h), chunk):
        v, l = decmod._predict(
            w, h[j : j + chunk], None if targets is None else targets[j : j + chunk]
        )
        p.append(v)
        if l is not None:
            loss.append(l)
    return torch.cat(p), torch.cat(loss) if loss else None
