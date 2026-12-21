"""Post-hoc check of original response formatting on the same 128 prompts.
A leading double newline may precede an otherwise exact sentence. No token
is forced. An unmatched prefix is counted as a failure at its first mismatch.
"""

import json, sys
import numpy as np
import torch
from states import Batch, stream, load, matrix, gain, test_order
from prepare import enc, RESP, groupset
from mblock import norm
from engine import OUT, init, log

prefix = enc("\n\n")
paths = [
    enc("\n\n" + sp + "It is " + answer + ".<|im_end|>")
    for sp in ("", " ")
    for answer in ("negative", "positive")
]
assert len(prefix) == 1 and all(
    len(r) == 6 and r[:1] == prefix and r[2:] == RESP[j % 2][1:]
    for j, r in enumerate(paths)
)


def batch():
    order = test_order()[:128]
    prompts, _ = groupset()["test"]
    seq = [prompts[i] + r[:-1] for i in order for r in paths]
    nodes = [
        (4 * i + b, j)
        for i in range(len(order))
        for b in range(4)
        for j in range(-5 if b % 2 == 0 else -2, 0)
    ]
    return Batch("newline", seq, nodes, None, {}, torch.tensor(order))


def evaluate():
    d = load("newline")
    f = {}
    e = matrix(f)
    g = gain(f)
    scores = [(norm(h, g) @ e.T).argmax(-1) for h in d["h"].split(256)]
    top = torch.cat(scores).view(-1, 2, 7).numpy()
    assert np.array_equal(top[:, 0, 0], top[:, 1, 0])
    origin = np.load(OUT / "base_sst.npz")
    assert np.array_equal(origin["idx"], d["cluster"].numpy())
    trial = np.full((len(top), 6), -1, dtype=np.int64)
    em4 = origin["em4"][0].copy()
    em5 = origin["em5"][0].copy()
    valid = origin["valid"][0].copy()
    for i in range(len(top)):
        first = origin["chosen"][0, i, 0]
        if first != prefix[0]:
            continue
        trial[i, 0] = first
        start = int(top[i, 0, 0] == paths[2][1])
        row = top[i, start]
        positive = int(row[2] == RESP[1][2])
        j = 5 if positive else 3
        tokens = list(row[:3]) + list(row[j : j + 2])
        for k, t in enumerate(tokens, 1):
            trial[i, k] = t
            if t != paths[2 * start + positive][k]:
                break
        good = trial[i, 3] == origin["y"][7 * i + 2]
        em4[i] = good and np.array_equal(trial[i, :5], paths[2 * start + positive][:5])
        valid[i] = np.array_equal(trial[i], paths[2 * start + positive])
        em5[i] = good and valid[i]
    np.savez_compressed(
        OUT / "newline.npz",
        path=trial,
        idx=origin["idx"],
        em4=em4,
        em5=em5,
        valid=valid,
    )
    out = dict(
        start_blank=int((trial[:, 0] == prefix[0]).sum()),
        em4=int(em4.sum()),
        em5=int(em5.sum()),
        valid=int(valid.sum()),
    )
    log("whitespace", out)
    (OUT / "newline.json").write_text(json.dumps(out))


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        if "score" not in sys.argv:
            stream([batch()], {}, False)
        if "states" not in sys.argv:
            evaluate()
