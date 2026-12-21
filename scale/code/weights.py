"""Read the fitted text tensors from the original checkpoint and saved increments.
Example from code/: M=4B FAST=1 python weights.py classic_same atg
"""

from engine import E, O, G, L, D, OUT, prefix, init, loadlayer, log
from fit import add
from states import embed, params, gain
import torch
import json, sys


def factors(group, arm):
    cases = json.loads((OUT / "cases.json").read_text())
    pair = next((c for c in cases if (c["group"], c["arm"]) == (group, arm)), None)
    if pair is None:
        raise KeyError("See this size's cases.json for the available comparisons")
    spec = torch.load(OUT / "selected.pt", map_location="cpu", weights_only=True)
    return spec["a"], spec["bs"][pair["fit"]]


def merged_layer(i, f, a, b):
    layer = loadlayer(i)
    for key, w in layer.items():
        layer[key] = add(w, prefix(i) + key, f)
    if i == L - 1:
        layer[D] = layer[D] + a @ b
    return layer


def text_tensors(group, arm):
    """Yield (name, first row, FP32 tensor). Large tables come in row chunks.
    The caller should disable autograd. Reuse the same table for tied output.
    """
    a, b = factors(group, arm)
    f = params()
    for key in sorted(set([E, O])):
        for i in range(0, 248320, 8192):
            yield key, i, embed(key, slice(i, i + 8192), f)
    for i in range(L):
        layer = merged_layer(i, f, a, b)
        for key, w in layer.items():
            yield prefix(i) + key, 0, w
        del layer, w
    yield G, 0, gain(f)


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        a, b = factors(*sys.argv[1:3])
        w = merged_layer(L - 1, params(), a, b)
        log("merged final down projection", list(w[D].shape), float((a @ b).norm()))
