"""Qwen3.5 FP32 prefix-trie forward, with optional local statistics.

Build: gcc -O3 -mavx2 -mfma -ffp-contract=fast -fopenmp -fPIC -shared mdelta.c -lm -o mdelta.so
"""

import ctypes as ct
from pathlib import Path

import torch
import torch.nn.functional as F

_lib = ct.CDLL(str(Path(__file__).resolve().with_name("mdelta.so")))
_rec = _lib.recurrence
_rec.argtypes = [ct.c_void_p] * 12 + [ct.c_int] * 4
_rec.restype = None


def _rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def norm(x, weight):
    return _rms(x) * (1.0 + weight)


def _unit(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def proj(x, w, trace=None):
    z = F.linear(x, w)
    if trace is not None:
        trace.keep(w, x, z)
    return z


def _run(q, k, v, beta, g, path, depth):
    n, heads, width = q.shape
    h = torch.empty_like(q)
    u = torch.empty_like(q)
    floats = (q, k, v, beta, g, k, u, g)
    assert all(
        x.is_contiguous() and x.device.type == "cpu" and x.dtype == torch.float32
        for x in floats
    )
    assert all(
        x.is_contiguous() and x.dtype == torch.long and x.device.type == "cpu"
        for x in (path, depth)
    )
    assert q.shape == k.shape == v.shape and width == 128
    assert beta.shape == g.shape == (n, heads)
    assert len(path) == n and path.ndim == 2 and depth.shape == (n,)
    assert int(path.min()) >= 0 and int(path.max()) < n
    assert int(depth.min()) >= 0 and int(depth.max()) < path.shape[1]
    _rec(
        *(x.data_ptr() for x in (*floats, path, depth, h, u)),
        n,
        path.size(1),
        heads,
        torch.get_num_threads(),
    )
    return h


def _history(groups, depth):
    n = len(depth)
    width = max(grid.size(1) for grid, *_ in groups)
    path = torch.zeros(n, width, dtype=torch.long)
    for grid, r, c, dst in groups:
        path[dst, : grid.size(1)] = grid.index_select(0, r)
    assert torch.equal(path[torch.arange(n), depth], torch.arange(n))
    rel = depth[:, None] - torch.arange(1, 4)
    parents = path.gather(1, rel.clamp_min(0)).masked_fill_(rel < 0, -1)
    assert (parents[:, 0] < torch.arange(n)).all()
    return path, parents


def linear(a, w, groups, depth, trace):
    p = "linear_attn."

    def u(s):
        return w[p + s + ".weight"]

    mix = proj(a, u("in_proj_qkv"), trace)
    beta = proj(a, u("in_proj_b"), trace).sigmoid()
    g = -w[p + "A_log"].exp() * F.softplus(
        proj(a, u("in_proj_a"), trace) + w[p + "dt_bias"]
    )
    kern = u("conv1d")[:, 0]
    if trace is not None:
        trace.conv(mix, kern)
        trace.balance("linear_attn.A_log", -g)
        trace.balance("linear_attn.dt_bias", beta)
    n, hv = beta.shape
    hk = (mix.shape[-1] // 128 - hv) // 2
    assert hv % hk == 0 and kern.shape == (128 * (2 * hk + hv), 4)
    path, parents = _history(groups, depth)
    q = torch.empty(n, hv, 128)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    gc = torch.empty_like(g)
    for pos in range(0, n, 512):
        sl = slice(pos, pos + 512)
        gc[sl] = g[path[sl]].cumsum(1)[torch.arange(len(path[sl])), depth[sl]]
        xv = mix[sl] * kern[:, 3]
        for j in range(3):
            index = parents[sl, j]
            src = mix.index_select(0, index.clamp_min(0))
            src.masked_fill_((index < 0)[:, None], 0.0)
            xv.addcmul_(src, kern[:, 2 - j])
        qs, ks, vs = (
            F.silu(xv, inplace=True).view(len(xv), -1, 128).split((hk, hk, hv), 1)
        )
        # In grouped-value attention each key/query maps to consecutive value heads.
        q[sl].view(len(xv), hk, hv // hk, 128).copy_(
            (_unit(qs) * (128**-0.5)).unsqueeze(2)
        )
        k[sl].view(len(xv), hk, hv // hk, 128).copy_(_unit(ks).unsqueeze(2))
        v[sl] = vs
        del src, qs, ks, vs, xv
    del mix, g
    h = _run(q, k, v, beta, gc, path, depth)
    del q, k, v
    if trace is not None:
        trace.balance("linear_attn.norm.weight", h)
    z = _rms(h).mul_(u("norm")).view(n, -1)
    del h
    gate = F.silu(proj(a, u("in_proj_z"), trace), inplace=True)
    return proj(z.mul_(gate), u("out_proj"), trace)


def full(a, w, groups, depth, trace):
    def u(s):
        return w["self_attn." + s + ".weight"]

    dim = u("q_norm").numel()
    assert dim == 256
    q, gate = proj(a, u("q_proj"), trace).view(len(a), -1, 2 * dim).chunk(2, dim=-1)
    k = proj(a, u("k_proj"), trace).view(len(a), -1, dim)
    v = proj(a, u("v_proj"), trace).view_as(k)
    if trace is not None:
        trace.balance("self_attn.q_norm.weight", q)
        trace.balance("self_attn.k_norm.weight", k)
    q = norm(q, u("q_norm"))
    k = norm(k, u("k_norm"))
    f = 1.0 / (1e7 ** (torch.arange(0, 64, 2).float() / 64))
    angles = torch.outer(depth.float(), f).repeat(1, 2)[:, None, :]
    cos = angles.cos()
    sin = angles.sin()
    for a0 in (q, k):
        x = a0[..., :64]
        a0[..., :64] = x * cos + torch.cat([-x[..., 32:], x[..., :32]], -1) * sin
    repeat = q.size(1) // k.size(1)
    h = torch.empty_like(q)
    for grid, r, c, dst in groups:
        if len(dst) == 0:
            continue
        y = F.scaled_dot_product_attention(
            q[grid].transpose(1, 2),
            k[grid].transpose(1, 2).repeat_interleave(repeat, dim=1),
            v[grid].transpose(1, 2).repeat_interleave(repeat, dim=1),
            is_causal=True,
        )
        h[dst] = y.transpose(1, 2)[r, c]
    return proj(h.mul_(gate.sigmoid()).flatten(1), u("o_proj"), trace)


def block(x, w, groups, depth, typ, trace=None, last_sel=None):
    """Output is [node,hidden] or (residual, gated MLP inputs) at last_sel."""
    assert typ in ("full_attention", "linear_attention")
    if trace is not None:
        assert last_sel is None
        trace.balance("input_layernorm.weight", x)
    a = norm(x, w["input_layernorm.weight"])
    y = (full if typ == "full_attention" else linear)(a, w, groups, depth, trace)
    y.add_(x)
    del a
    if trace is not None:
        trace.balance("post_attention_layernorm.weight", y)
    if last_sel is not None:
        y = y[last_sel]
    a = norm(y, w["post_attention_layernorm.weight"])
    h = F.silu(proj(a, w["mlp.gate_proj.weight"], trace), inplace=True)
    h.mul_(proj(a, w["mlp.up_proj.weight"], trace))
    if last_sel is not None:
        return y, h
    y.add_(proj(h, w["mlp.down_proj.weight"], trace))
    return y
