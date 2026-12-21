"""Text-only prefix sharing. All paths are causal and evaluated with a zero recurrent state."""

import torch
from torch.nn import functional as F

from layers import _delta, _rms, norm


def proj(x, w, trace):
    z = F.linear(x, w)
    trace.keep(w, x, z)
    return z


def linear(a, w, groups, trace):
    p = "linear_attn."

    def u(s):
        return w[p + s + ".weight"]

    mix = proj(a, u("in_proj_qkv"), trace)
    b = proj(a, u("in_proj_b"), trace).sigmoid()
    g = -w[p + "A_log"].exp() * F.softplus(proj(a, u("in_proj_a"), trace) + w[p + "dt_bias"])
    h = torch.empty(len(a), 2048)
    kern = u("conv1d")[:, 0]
    trace.conv(mix, kern)
    trace.balance("linear_attn.A_log", -g)
    trace.balance("linear_attn.dt_bias", b)
    # Depthwise causal convolution uses at most four left-context values.
    for grid, r, c, dst in groups:
        batch, t = grid.size()
        raw = mix[grid]
        xv = raw * kern[:, 3]
        for k in (1, 2, 3):
            if t > k:
                xv[:, k:].addcmul_(raw[:, :-k], kern[:, 3 - k])
        del raw
        q, k, v = F.silu(xv, inplace=True).split((2048, 2048, 2048), -1)
        z = _delta(
            q.reshape(batch, t, 16, 128),
            k.reshape(batch, t, 16, 128),
            v.reshape(batch, t, 16, 128),
            b[grid],
            g[grid],
        )
        h[dst] = z[r, c].flatten(1)
        del z, q, k, v, xv
    del mix
    gate = F.silu(proj(a, u("in_proj_z"), trace), inplace=True)
    trace.balance("linear_attn.norm.weight", h.view(-1, 16, 128))
    x = _rms(h.view(-1, 16, 128)).mul_(u("norm")).view(-1, 2048)
    return proj(x.mul_(gate), u("out_proj"), trace)


def full(a, w, groups, depth, trace):
    def u(s):
        return w["self_attn." + s + ".weight"]

    both = proj(a, u("q_proj"), trace).view(-1, 8, 512)
    q, gate = both.chunk(2, dim=-1)
    k = proj(a, u("k_proj"), trace).view(-1, 2, 256)
    v = proj(a, u("v_proj"), trace).view(-1, 2, 256)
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
    h = torch.empty(len(a), 8, 256)
    for grid, r, c, dst in groups:
        y = F.scaled_dot_product_attention(
            q[grid].transpose(1, 2),
            k[grid].transpose(1, 2).repeat_interleave(4, dim=1),
            v[grid].transpose(1, 2).repeat_interleave(4, dim=1),
            is_causal=True,
        )
        h[dst] = y.transpose(1, 2)[r, c]
    return proj(h.mul_(gate.sigmoid()).flatten(1), u("o_proj"), trace)


def block(x, w, groups, depth, typ, trace):
    trace.balance("input_layernorm.weight", x)
    a = norm(x, w["input_layernorm.weight"])
    y = full(a, w, groups, depth, trace) if typ == "full_attention" else linear(a, w, groups, trace)
    y.add_(x)
    trace.balance("post_attention_layernorm.weight", y)
    a = norm(y, w["post_attention_layernorm.weight"])
    gate = proj(a, w["mlp.gate_proj.weight"], trace)
    h = F.silu(gate, inplace=True) * proj(a, w["mlp.up_proj.weight"], trace)
    y.add_(proj(h, w["mlp.down_proj.weight"], trace))
    return y
