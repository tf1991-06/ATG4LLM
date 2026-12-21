"""Optional short-sequence AVX2 CPU inference. Build from experiment with
gcc -O3 -mavx2 -mfma -ffp-contract=fast -fopenmp -shared -fPIC fast/delta.c -lm -o fast/delta.so
Use fast.install() before decode_cached.generate.
"""

import ctypes as ct
from pathlib import Path

import torch
import torch.nn.functional as F

import decode_cached as d

_lib = ct.CDLL(str(Path(__file__).with_name("delta.so")))
_rec = _lib.recurrence
_rec.argtypes = [ct.c_void_p] * 12 + [ct.c_int] * 4
_rec.restype = None


def _run(q, k, v, beta, g, kc, uc, gc, path, depth=None):
    n = len(q)
    h = torch.empty_like(q)
    u = uc[:n] if depth is not None else torch.empty_like(q)
    floats = (q, k, v, beta, g, kc, uc, gc, h, u)
    assert all(
        x.is_contiguous() and x.device.type == "cpu" and x.dtype == torch.float32 for x in floats
    )
    assert path.is_contiguous() and path.dtype == torch.long and path.device.type == "cpu"
    assert q.shape == k.shape == v.shape == (n, 16, 128) and beta.shape == g.shape == (n, 16)
    assert kc.shape == uc.shape == (len(gc), 16, 128) and gc.shape[1:] == (16,)
    assert len(path) == n and path.ndim == 2
    assert depth is None or (
        depth.is_contiguous() and depth.shape == (n,) and depth.dtype == torch.long
    )
    _rec(
        *(x.data_ptr() for x in floats[:8]),
        path.data_ptr(),
        depth.data_ptr() if depth is not None else None,
        h.data_ptr(),
        u.data_ptr(),
        n,
        path.size(1),
        int(depth is not None),
        torch.get_num_threads(),
    )
    return h, u


def _step_linear(a, get, state, path, valid, loc):
    kc, uc, gc, last, conv = state
    mix, beta, g, kernel = d._linear_in(a, get)
    xv = mix * kernel[:, 3]
    for j in (1, 2, 3):
        xv.addcmul_(conv[-j], kernel[:, 3 - j])
    conv.pop(0)
    conv.append(mix)
    q, k, v = F.silu(xv, inplace=True).view(-1, 3, 16, 128).unbind(1)
    q, k = d._unit(q) * (128**-0.5), d._unit(k)
    last.add_(g)
    prev = path[:, :-1].masked_fill(~valid[:, :-1], -1)
    h, u = _run(q, k, v.contiguous(), beta, last, kc, uc, gc, prev)
    kc[loc], uc[loc], gc[loc] = k, u, last
    return d._linear_out(a, h, get)


def _history(groups, n):
    width = max(grid.size(1) for grid, *_ in groups)
    path = torch.zeros(n, width, dtype=torch.long)
    depth = torch.empty(n, dtype=torch.long)
    for grid, r, c, dst in groups:
        path[dst, : grid.size(1)] = grid.index_select(0, r)
        depth[dst] = c
    # Every strict ancestor is already available in a prefix trie.
    assert torch.equal(path[torch.arange(n), depth], torch.arange(n))
    relative = depth[:, None] - torch.arange(1, 4)
    parents = path.gather(1, relative.clamp_min(0)).masked_fill_(relative < 0, -1)
    assert (parents[:, 0] < torch.arange(n)).all()
    return path, depth, parents


def _linear(a, get, groups, extra, tail, last):
    n = len(a)
    path, depth, parents = _history(groups, n)
    mix, beta, g, kernel = d._linear_in(a, get)
    if extra:
        raw = mix[tail.clamp_min(0)].masked_fill_((tail < 0)[..., None], 0.0)
    kc = torch.empty(n + extra, 16, 128)
    uc = torch.empty_like(kc)
    gc = torch.empty(n + extra, 16)
    gc[:n] = g[path].cumsum(1)[torch.arange(n), depth]
    q = torch.empty(n, 16, 128)
    v = torch.empty_like(q)
    for pos in range(0, n, 512):
        part = slice(pos, pos + 512)
        xv = mix[part] * kernel[:, 3]
        for j in range(3):
            index = parents[part, j]
            src = mix.index_select(0, index.clamp_min(0))
            src.masked_fill_((index < 0)[:, None], 0.0)
            xv.addcmul_(src, kernel[:, 2 - j])
        qs, ks, vs = F.silu(xv, inplace=True).view(-1, 3, 16, 128).unbind(1)
        q[part] = d._unit(qs) * (128**-0.5)
        kc[:n][part] = d._unit(ks)
        v[part] = vs
    del mix
    h, _ = _run(q, kc[:n], v, beta, gc[:n], kc, uc, gc, path, depth)
    state = (kc, uc, gc, gc[last], list(raw.unbind(1))) if extra else None
    return d._linear_out(a, h, get), state


def install(prefill=True, step=True):
    if prefill:
        d._linear = _linear
    if step:
        d._step_linear = _step_linear
