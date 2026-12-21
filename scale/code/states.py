"""Stream original or adapted text weights through a shared-prefix batch."""

import sys
import torch
import numpy as np
from safetensors.torch import load_file
from engine import (
    MODEL,
    E,
    O,
    D,
    G,
    L,
    H,
    TYPES,
    OUT,
    init,
    loadlayer,
    pack,
    prefix,
    readkey,
    log,
)
from mblock import block
from fit import add, change
from prepare import ta, groupset
from corpora import wiki, news
from anchors import external


def params(base=False):
    return {} if base else load_file(str(OUT / "plain_local.safetensors"))


def embed(key, ids, f):
    z = readkey(key, ids)
    if f:
        z = change(z, f[key + "|a"][ids] @ f[key + "|b"])
    return z


def matrix(f):
    z = torch.empty(248320, H)
    for i in range(0, len(z), 8192):
        sl = slice(i, i + 8192)
        z[sl] = embed(O, sl, f)
    return z


def gain(f):
    return add(readkey(G), G, f)


def path(name):
    return OUT / ("temp_" + name + ".pt")


def load(name):
    return torch.load(path(name), map_location="cpu", weights_only=True, mmap=True)


def test_order():
    return np.random.default_rng(35519).permutation(872)


class Batch:
    def __init__(self, name, seq, sel, answers, f, cluster=None):
        ids, self.depth, self.groups, _, idx = pack(seq)
        self.convert = torch.tensor([idx[j][k] for j, k in sel])
        self.name = name
        self.y = answers
        self.cluster = cluster
        self.x = embed(E, ids, f)
        log("data", name, len(self.x), len(self.convert))

    def step(self, w, i, ab):
        if i < L - 1:
            self.x = block(self.x, w, self.groups, self.depth, TYPES[i])
            return
        y, x = block(
            self.x, w, self.groups, self.depth, TYPES[i], last_sel=self.convert
        )
        h = torch.addmm(y, x, w[D].T)
        self.x = None
        part = dict(h=h, y=self.y, cluster=self.cluster)
        if ab is None:
            part["x"] = x
        elif ab is not False:
            a, bs = ab
            part["v"] = x @ bs.transpose(1, 2)
            # Store a small sample for explicit merged-weight checks.
            part["sample_x"] = x[:16].clone()
            part["sample_res"] = y[:16].clone()
        torch.save(part, path(self.name))


def sst(name, split, order, f):
    if split == "test":
        # Two paths share the answer stem. Evaluate every vocabulary item at each
        # node, stop tracing as soon as an unrestricted argmax leaves this trie.
        from prepare import RESP

        prompts, y = groupset()[split]
        paths = [prompts[i] + r[:-1] for i in order for r in RESP]
        nodes = [
            (2 * j + b, k)
            for j in range(len(order))
            for b in (0, 1)
            for k in range(-5 if b == 0 else -2, 0)
        ]
        both = torch.tensor(RESP[0] + RESP[1][-2:]).repeat(len(order), 1)
        both[:, 2] = torch.tensor(RESP)[y[list(order)], 2]
        return Batch(name, paths, nodes, both.flatten(), f, torch.tensor(list(order)))
    seq, tgt = ta(split)
    return Batch(
        name,
        [seq[i] for i in order],
        [(j, k) for j in range(len(order)) for k in range(-5, 0)],
        tgt.view(-1, 5)[list(order)].flatten(),
        f,
        torch.tensor(list(order)),
    )


def lm(name, data, f):
    seq = [s[:-1] for s, c in data]
    return Batch(
        name,
        seq,
        [(i, j) for i in range(len(seq)) for j in range(16)],
        torch.tensor([s[1:] for s, c in data]).flatten(),
        f,
        torch.tensor([c for s, c in data]),
    )


def stream(batches, f, ab):
    log("start", sum(len(t.x) for t in batches))
    for i in range(L):
        w = loadlayer(i)
        if f:
            for k in w:
                w[k] = add(w[k], prefix(i) + k, f)
        for b in batches:
            b.step(w, i, ab)
        del w
        if i % 3 == 0 or i == L - 1:
            log("layer", i)
    log("states complete")


def fitdata():
    from protection import protection

    f = params()
    seq, indices = external()
    bs = [
        sst("tr" + str(j), "train", range(256 * j, 256 * (j + 1)), f) for j in range(2)
    ]
    bs += [sst("dev", "dev", range(192), f), Batch("aux", seq, indices, None, f)]
    guard = protection()
    bs += [lm("guard", [(v, i) for i, v in enumerate(guard)], f)]
    stream(bs, f, None)


def base():
    from newline import batch

    f = params(True)
    n = {"2B": 512, "4B": 256, "9B": 128}[MODEL]
    stream(
        [
            sst("base_sst", "test", test_order()[:128], f),
            lm("base_wiki", wiki()[:n], f),
            lm("base_news", news()[:n], f),
            batch(),
        ],
        f,
        False,
    )


def test(ns, nw, na):
    f = params()
    spec = torch.load(OUT / "selected.pt", weights_only=True)
    bs = []
    parts = {}
    for name, total, step, rows in [
        ("sst", ns, 128, None),
        ("wiki", nw, 256, wiki()),
        ("news", na, 256, news()),
    ]:
        parts[name] = []
        for j in range(0, total, step):
            key = name + str(j)
            end = min(j + step, total)
            parts[name].append(key)
            bs.append(
                sst(key, "test", test_order()[j:end], f)
                if rows is None
                else lm(key, rows[j:end], f)
            )
    stream(bs, f, (spec["a"], spec["bs"]))
    import json

    (OUT / "parts.json").write_text(json.dumps(parts))


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        dict(fit=fitdata, base=base, test=test)[sys.argv[1]](*map(int, sys.argv[2:]))
