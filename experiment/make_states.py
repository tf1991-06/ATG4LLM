"""Collect causal states before the last down-projection; never change the model architecture."""

import hashlib
import os
import sys
from pathlib import Path

import torch

from anchors import external
from data import enc
from engine import init, log
from fit import LAST
from retention import SHA, sample
from shared import prefill, prepare
from tasks import OUT, RESP, batchsets, groupset, ta

STATE = Path("state")
STATE.mkdir(exist_ok=True)


def dump(file, data):
    file = Path(file)
    temp = file.with_suffix(".part")
    torch.save(data, temp)
    temp.replace(file)


def readstate(name):
    return torch.load(STATE / (name + ".pt"), weights_only=True)


def collect(w, seq, pick, maxnodes=4300):
    ys = []
    xs = []
    assert sorted(j for j, _ in pick) == [j for j, _ in pick]
    lo = n = 0
    for j, s in enumerate(seq):
        n += len(s)
        if j < len(seq) - 1 and n < maxnodes:
            continue
        y, x = prefill(w, seq[lo : j + 1], [(i - lo, p) for i, p in pick if lo <= i <= j])
        ys.append(y)
        xs.append(x)
        lo = j + 1
        n = 0
        log("progress", lo, len(seq))
    return torch.cat(ys), torch.cat(xs)


def learn():
    w = prepare("plain")
    train, t = ta("train")
    dev, d = ta("dev")
    a, sel = external()
    joined = train + dev
    pos = [(i, p) for i in range(len(joined)) for p in range(-5, 0)]
    y, x = collect(w, joined + a, pos + [(i + len(joined), j) for i, j in sel], 5900)
    h = torch.addmm(y, x, w[LAST].T)
    assert len(h) == 1280 + 640 + 988 + 127
    dump(OUT / "plain_cache.pt", dict(y=t, t=d, x=x, h=h, res=y))
    log("learn", h.shape)


def test():
    w = prepare("plain")
    seq, labels = groupset()["test"]
    batches = []
    for batch, js in enumerate(batchsets(seq, 4300)):
        file = STATE / f"test_{batch}.pt"
        if file.exists():
            batches.append(torch.load(file, weights_only=True))
            continue
        ss = []
        loc = []
        for j in js:
            k = len(ss)
            for r in RESP:
                ss.append(seq[j] + r[:-1])
            loc.extend([(k, pos) for pos in range(-5, 0)] + [(k + 1, -2), (k + 1, -1)])
        y, x = prefill(w, ss, loc)
        item = (js, y.view(len(js), 7, -1), x.view(len(js), 7, -1))
        dump(file, item)
        batches.append(item)
        log("sst", sum(len(v[0]) for v in batches))
    ix = torch.tensor(sum([q[0] for q in batches], []))
    assert sorted(ix.tolist()) == list(range(872))
    y, x = [torch.cat([q[z] for q in batches])[ix.argsort()] for z in (1, 2)]
    dump(STATE / "test.pt", dict(res=y, x=x, label=labels))


def ptb(src):
    old, used = sample()
    data = Path(os.getenv("PTB_FILE", "nlp/ptb.test.txt")).read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA
    docs = data.decode().splitlines()
    order = sorted(
        range(len(docs)), key=lambda j: hashlib.sha256(("ATG-PTB1-" + str(j)).encode()).digest()
    )
    nxt = []
    new = []
    ban = set(old)
    skip = set(tuple(v) for v in used)
    for j in order:
        if j in ban:
            continue
        s = enc(docs[j].strip())[:17]
        if len(s) < 17 or tuple(s) in skip:
            continue
        skip.add(tuple(s))
        nxt.append(j)
        new.append(s)
        if len(new) == 256:
            break
    assert len(new) == 256 and not set(nxt) & ban
    # First half held out from the preceding benchmark. Second half repeats that benchmark.
    seq = new + used
    idx = nxt + old
    w = prepare(src)
    y, x = collect(w, [q[:-1] for q in seq], [(i, j) for i in range(512) for j in range(16)], 4100)
    t = torch.tensor([q[1:] for q in seq]).flatten()
    dump(STATE / ("ptb_" + src + ".pt"), dict(res=y, x=x, row=idx, t=t))
    log("ptb", src, len(y))


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        arg = sys.argv[1]
        if arg == "learn":
            learn()
        elif arg == "test":
            test()
        else:
            ptb(arg)
