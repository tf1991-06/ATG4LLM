"""Layer-streamed Qwen3.5-0.8B text model. Prefix sharing is causal."""

import json
import os
import resource
import time
from pathlib import Path

import torch
from safetensors import safe_open

P = "model.language_model."
E = P + "embed_tokens.weight"
G = P + "norm.weight"
D = "mlp.down_proj.weight"
prefix = lambda i: P + f"layers.{i}."
ROOT = Path("model/model.safetensors")
TYPES = json.loads(Path("model/config.json").read_text())["text_config"]["layer_types"]


def init():
    torch.set_num_threads(int(os.environ.get("CORES", "5")))
    torch.set_num_interop_threads(1)
    torch.manual_seed(3511)
    torch.set_grad_enabled(False)


def mem():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def log(*s):
    print(time.strftime("%H:%M:%S"), *s, "peak MiB", round(mem(), 1), flush=True)


def loadlayer(i):
    pre = prefix(i)
    with safe_open(ROOT, framework="pt") as f:
        return {k[len(pre) :]: f.get_tensor(k).float() for k in f.keys() if k.startswith(pre)}


def readkey(k, ids=None):
    with safe_open(ROOT, framework="pt") as f:
        a = f.get_tensor(k)
        return (a if ids is None else a[ids]).float()


def pack(lines, control=False):
    trie = {}
    idx = []
    ids = []
    depth = []
    for line in lines:
        seq = []
        for j, i in enumerate(line):
            pre = (seq[-1] if j else -1, i)
            if pre not in trie:
                trie[pre] = len(ids)
                ids.append(i)
                depth.append(j)
            seq.append(trie[pre])
        idx.append(seq)
    lens = list(map(len, lines))
    groups = []
    seen = set()
    size = 10
    for n in range(0, len(idx), size):
        js = sorted(range(len(idx)), key=lens.__getitem__)[n : n + size]
        width = max(lens[j] for j in js)
        grid = []
        r = []
        c = []
        dst = []
        for i, j in enumerate(js):
            grid.append(idx[j] + [0] * (width - lens[j]))
            for p, t in enumerate(idx[j]):
                if t not in seen:
                    r.append(i)
                    c.append(p)
                    dst.append(t)
                    seen.add(t)
        groups.append(tuple(torch.tensor(a, dtype=torch.long) for a in [grid, r, c, dst]))
    assert len(seen) == len(ids)
    sel = [i[-1] for i in idx] if not control else [p for i in idx for p in i[1:-1]]
    return torch.tensor(ids), torch.tensor(depth), groups, torch.tensor(sel), idx
