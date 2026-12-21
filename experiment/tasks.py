import csv
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load_file

from data import enc
from engine import E, G, loadlayer, prefix, readkey
from fit import Emb, add
from nlp.data import load as sst

OUT = Path("results")
OUT.mkdir(exist_ok=True)


def prompt(s):
    return (
        "Classify the review. Reply with 'It is positive.' or 'It is negative.'\nReview: "
        + s
        + "\nAnswer:"
    )


RESP = [enc(" It is " + s + ".<|im_end|>") for s in ("negative", "positive")]


@lru_cache(None)
def groupset():
    return {
        k: ([enc(prompt(a)) for a, b in rs], torch.tensor([b for a, b in rs]))
        for k, rs in sst().items()
    }


def ta(split="train"):
    seq, y = groupset()[split]
    return [p + RESP[j][:-1] for p, j in zip(seq, y)], torch.tensor(RESP)[y].flatten()


def params(tag):
    if tag == "base":
        return {}
    path = OUT / (tag + ".safetensors")
    return load_file(str(path))


def mainweights(f):
    w = {G: add(readkey(G), G, f)}
    emb = torch.empty(248320, 1024)
    for i in range(0, len(emb), 8192):
        sl = slice(i, i + 8192)
        emb[sl] = Emb(f)[sl]
    w[E] = emb
    for i in range(24):
        for k, t in loadlayer(i).items():
            w[prefix(i) + k] = add(t, prefix(i) + k, f)
    assert len(w) == 320
    return w


def savecsv(path, rs):
    with path.open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rs[0].keys())
        w.writeheader()
        w.writerows(rs)


def batchsets(seq, limit=3600):
    order = sorted(range(len(seq)), key=lambda j: len(seq[j]))
    ss = []
    cnt = 0
    for j in order:
        n = len(seq[j]) - 20 + 5
        if cnt + n > limit and ss:
            yield ss
            ss = []
            cnt = 0
        ss.append(j)
        cnt += n
    if ss:
        yield ss
