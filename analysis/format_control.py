"""Separate format compliance from label discrimination with the same SST inputs."""

import gc

import matched as m
import torch


def report(w, tag, res, x, y):
    ref = torch.tensor(m.RESP)
    desired = ref[y]
    projection = w[m.LAST] if tag in ("base", "local") else m.projection("plain", tag)
    h = m.hidden(w, res.reshape(-1, 1024), x.reshape(-1, 3584), projection)
    pred, _ = m.project(w, h, chunk=192)
    agree = pred.reshape(-1, 5) == desired
    forced = (h.view(-1, 5, 1024)[:, 2] @ w[m.E][ref[:, 2]].T).argmax(1)
    result = {
        "model": tag,
        "n": len(y),
        "em5": int(agree.all(1).sum()),
        "em4": int(agree[:, :4].all(1).sum()),
        "forced_pair": int((forced == y).sum()),
    }
    m.log(result)
    return result


def main():
    seq, y = m.groupset()["test"]
    w = m.prepare("base")
    # For exact match the unrestricted argmax must equal every gold token
    # on its causal path. The label probe needs only the common first two.
    ss = [s + m.RESP[int(label)][:-1] for s, label in zip(seq, y)]
    r, x = m.collect(w, ss, [(j, k) for j in range(len(y)) for k in range(-5, 0)], 4100)
    rows = [report(w, "base", r, x, y)]
    del w, r, x
    gc.collect()
    w = m.prepare("plain")
    d = m.readstate("test")
    assert torch.equal(y, d["label"])
    idx = torch.stack([0 * y, 0 * y + 1, 0 * y + 2, 3 + 2 * y, 4 + 2 * y], 1)
    j = torch.arange(len(y))[:, None]
    for tag in ["local", "w00_168", "w01_168", "w00_167", "w01_338"]:
        rows.append(report(w, tag, d["res"][j, idx], d["x"][j, idx], y))
    m.savecsv(m.OUT / "format.csv", rows)


if __name__ == "__main__":
    m.init()
    with torch.inference_mode():
        main()
