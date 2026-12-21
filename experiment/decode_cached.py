"""Qwen3.5-0.8B CPU FP32, causal text inference with a flat weight mapping.

Generation accepts ragged lists of token IDs. For short prompts we keep one
copy per unique prefix of (K,V) or (K,U,G), where U is the delta innovation
and G the cumulative log decay. No adapter, candidate mask, answer template,
or forced stopping token is used. Generation has no access to later labels.
"""

import torch
import torch.nn.functional as F

P = "model.language_model."
E = P + "embed_tokens.weight"
G = P + "norm.weight"
VOCAB = 248320
EPS = 1.0e-6


def _rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


def _norm(x, w):
    return _rms(x) * (1.0 + w)


def _unit(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + EPS)


def _rope(depth):
    freq = 1.0 / (1.0e7 ** (torch.arange(0, 64, 2).float() / 64))
    a = torch.outer(depth.float(), freq).repeat(1, 2)[:, None, :]
    return a.cos(), a.sin()


def _qkv(a, get, rope):
    def w(n):
        return get("self_attn." + n + ".weight")

    q, gate = F.linear(a, w("q_proj")).view(-1, 8, 512).chunk(2, -1)
    k = F.linear(a, w("k_proj")).view(-1, 2, 256)
    v = F.linear(a, w("v_proj")).view(-1, 2, 256)
    q, k = _norm(q, w("q_norm")), _norm(k, w("k_norm"))
    cos, sin = rope
    for x in (q, k):
        y = x[..., :64]
        x[..., :64] = y * cos + torch.cat((-y[..., 32:], y[..., :32]), -1) * sin
    return q, k, v, gate


def _attention(q, k, v, mask=None):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2).repeat_interleave(4, dim=1),
        v.transpose(1, 2).repeat_interleave(4, dim=1),
        is_causal=(mask is None),
        attn_mask=mask,
    ).transpose(1, 2)


def _full(a, get, rope, groups, extra):
    q, k, v, gate = _qkv(a, get, rope)
    h = torch.empty(len(a), 8, 256)
    for grid, r, c, dst in groups:
        out = _attention(q[grid], k[grid], v[grid])
        h[dst] = out[r, c]
    state = None
    if extra:

        def extend(x):
            z = x.new_empty(len(x) + extra, *x.shape[1:])
            z[: len(x)] = x
            return z

        state = (extend(k), extend(v))
    return F.linear(h.mul_(gate.sigmoid()).flatten(1), get("self_attn.o_proj.weight")), state


def _step_full(a, get, rope, state, path, valid, loc):
    q, k, v, gate = _qkv(a, get, rope)
    kc, vc = state
    kc[loc], vc[loc] = k, v
    h = _attention(q[:, None], kc[path], vc[path], valid[:, None, None, :])[:, 0]
    return F.linear(h.mul_(gate.sigmoid()).flatten(1), get("self_attn.o_proj.weight"))


def _delta(q, k, v, beta, g):
    # Solve the causal recurrence U = beta * (V - predicted V) by
    # forward substitution, equivalent to the sequential Gated DeltaNet.
    q = _unit(q).transpose(1, 2) * (128**-0.5)
    k = _unit(k).transpose(1, 2)
    beta = beta.transpose(1, 2).unsqueeze(-1)
    g = g.transpose(1, 2).cumsum(-1)
    decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp_().tril_()
    kt = k.transpose(-1, -2)
    lower = ((k * beta) @ kt) * decay
    u = torch.linalg.solve_triangular(
        lower, beta * v.transpose(1, 2), upper=False, unitriangular=True
    )
    z = (((q @ kt) * decay) @ u).transpose(1, 2)
    return z, k.transpose(1, 2), u.transpose(1, 2), g.transpose(1, 2)


def _linear_in(a, get):
    def w(n):
        return get("linear_attn." + n)

    mix = F.linear(a, w("in_proj_qkv.weight"))
    beta = F.linear(a, w("in_proj_b.weight")).sigmoid()
    g = -w("A_log").exp() * F.softplus(F.linear(a, w("in_proj_a.weight")) + w("dt_bias"))
    return mix, beta, g, w("conv1d.weight")[:, 0]


def _linear_out(a, h, get):
    gate = F.silu(F.linear(a, get("linear_attn.in_proj_z.weight")), inplace=True)
    y = _rms(h.reshape(-1, 16, 128)).mul_(get("linear_attn.norm.weight"))
    return F.linear(y.view(-1, 2048).mul_(gate), get("linear_attn.out_proj.weight"))


def _linear(a, get, groups, extra, tail, last):
    mix, beta, g, kernel = _linear_in(a, get)
    h = torch.empty(len(a), 2048)
    state = None
    if extra:
        kc = torch.empty(len(a) + extra, 16, 128)
        uc = torch.empty_like(kc)
        gc = torch.empty(len(a) + extra, 16)
    for grid, r, c, dst in groups:
        batch, width = grid.shape
        raw = mix[grid]
        xv = raw * kernel[:, 3]
        for j in (1, 2, 3):
            if width > j:
                xv[:, j:].addcmul_(raw[:, :-j], kernel[:, 3 - j])
        del raw
        q, k, v = F.silu(xv, inplace=True).reshape(batch, width, 3, 16, 128).unbind(2)
        z, kk, uu, gg = _delta(q, k, v, beta[grid], g[grid])
        h[dst] = z[r, c].flatten(1)
        if extra:
            kc[dst], uc[dst], gc[dst] = kk[r, c], uu[r, c], gg[r, c]
    if extra:
        raw_tail = mix[tail.clamp_min(0)].masked_fill_((tail < 0)[..., None], 0.0)
        state = (kc, uc, gc, gc[last], list(raw_tail.unbind(1)))
    return _linear_out(a, h, get), state


def _step_linear(a, get, state, path, valid, loc):
    kc, uc, gc, last, conv = state
    mix, beta, g, kernel = _linear_in(a, get)
    xv = mix * kernel[:, 3]
    for j in (1, 2, 3):
        xv.addcmul_(conv[-j], kernel[:, 3 - j])
    conv.pop(0)
    conv.append(mix)
    q, k, v = F.silu(xv, inplace=True).view(-1, 3, 16, 128).unbind(1)
    q, k = _unit(q) * (128**-0.5), _unit(k)
    last.add_(g)
    # The previous prefix alone predicts V. Include the current innovation
    # only after reading from that prefix. Padded prefix nodes contribute zero.
    prev = path[:, :-1]
    decay = (last[:, None, :] - gc[prev]).masked_fill_(~valid[:, :-1, None], -torch.inf)
    decay = decay.exp_().transpose(1, 2)
    dots = torch.stack([q, k], 2) @ kc[prev].permute(0, 2, 3, 1)
    read = dots.mul_(decay[:, :, None, :]) @ uc[prev].transpose(1, 2)
    u = (v - read[:, :, 1]) * beta[..., None]
    h = read[:, :, 0] + (q * k).sum(-1, keepdim=True) * u
    kc[loc], uc[loc], gc[loc] = k, u, last
    return _linear_out(a, h, get)


def _mlp(y, get):
    for z in y.split(2304):
        a = _norm(z, get("post_attention_layernorm.weight"))
        h = F.silu(F.linear(a, get("mlp.gate_proj.weight")), inplace=True)
        h.mul_(F.linear(a, get("mlp.up_proj.weight")))
        z.addmm_(h, get("mlp.down_proj.weight").T)
    return y


def _pack(seq, steps, control):
    # Node identity = (parent node, token). Padded suffix slots carry
    # index zero, and are never used as valid context during generation.
    trie, ids, depths, rows = {}, [], [], []
    for line in seq:
        row = []
        for j, token in enumerate(line):
            key = (row[-1] if j else -1, int(token))
            if key not in trie:
                trie[key] = len(ids)
                ids.append(key[1])
                depths.append(j)
            row.append(trie[key])
        rows.append(row)
    lens = torch.tensor(list(map(len, rows)), dtype=torch.long)
    if len(rows) == 0 or int(lens.min()) < (3 if control else 1):
        raise ValueError("Need nonempty prompts or controls of length >= 3.")
    width = int(lens.max())
    grid = torch.tensor([r + [0] * (width - len(r)) for r in rows])
    order = lens.argsort(stable=True).tolist()
    groups, seen = [], set()
    for i in range(0, len(rows), 10):
        batch = order[i : i + 10]
        r, c, dst = [], [], []
        for b, index in enumerate(batch):
            for t, node in enumerate(rows[index]):
                if node not in seen:
                    r.append(b)
                    c.append(t)
                    dst.append(node)
                    seen.add(node)
        if dst:
            groups.append(
                (
                    grid[batch, : len(rows[batch[-1]])],
                    torch.tensor(r),
                    torch.tensor(c),
                    torch.tensor(dst),
                )
            )
    extra = len(rows) * (steps - 1)
    new = torch.arange(len(ids), len(ids) + extra).view(steps - 1, len(rows)).T
    path = torch.cat((grid, new), 1)
    valid = F.pad(torch.arange(width)[None, :] < lens[:, None], (0, steps - 1), value=True)
    tail = torch.tensor([([-1, -1] + row)[-3:] for row in rows])
    last = torch.tensor([r[-1] for r in rows])
    sel = torch.tensor([p for r in rows for p in r[1:-1]]) if control else last
    return (
        torch.tensor(ids),
        _rope(torch.tensor(depths)),
        groups,
        extra,
        tail,
        last,
        sel,
        path,
        valid,
        lens,
    )


def _layer(w, i):
    prefix = P + f"layers.{i}."
    return lambda name: w[prefix + name]


def _prefill(w, seq, steps=1, control=False):
    ids, rope, groups, extra, tail, last, sel, path, valid, lens = _pack(seq, steps, control)
    x = w[E][ids]
    states = []
    for i in range(24):
        get = _layer(w, i)
        a = _norm(x, get("input_layernorm.weight"))
        if (i + 1) % 4 == 0:
            y, state = _full(a, get, rope, groups, extra)
        else:
            y, state = _linear(a, get, groups, extra, tail, last)
        y.add_(x)
        x = _mlp(y[sel] if i == 23 else y, get)
        states.append(state)
    return _norm(x, w[G]), (path, valid, lens, states)


def _step(w, previous, cache, offset):
    path, valid, lens, states = cache
    n = int(lens.max()) + offset + 1
    path, valid = path[:, :n], valid[:, :n]
    loc = path[:, -1]
    rope = _rope(lens + offset)
    x = w[E][previous]
    for i, state in enumerate(states):
        get = _layer(w, i)
        a = _norm(x, get("input_layernorm.weight"))
        if (i + 1) % 4 == 0:
            y = _step_full(a, get, rope, state, path, valid, loc)
        else:
            y = _step_linear(a, get, state, path, valid, loc)
        x = _mlp(y.add_(x), get)
    return _norm(x, w[G])


def _predict(w, hidden, targets=None):
    """Argmax over the full tied output projection, plus optional NLL in nats."""
    if not torch.isfinite(hidden).all():
        raise FloatingPointError("Non-finite hidden states.")
    top = torch.full((len(hidden),), -torch.inf)
    ids = torch.zeros_like(top, dtype=torch.long)
    if targets is not None:
        targets = torch.as_tensor(targets, dtype=torch.long)
        if targets.shape != ids.shape:
            raise ValueError(f"Expected targets of shape {tuple(ids.shape)}")
        gold, lse = top.clone(), top.clone()
    emb = w[E]
    for j in range(0, VOCAB, 8192):
        logits = F.linear(hidden, emb[j : min(VOCAB, j + 8192)])
        score, pos = logits.max(1)
        ids = torch.where(score > top, pos + j, ids)
        top = torch.maximum(top, score)
        if targets is not None:
            hit = (targets >= j) & (targets < j + logits.size(1))
            gold[hit] = logits[hit, targets[hit] - j]
            lse = torch.logaddexp(lse, torch.logsumexp(logits, dim=1))
    if not torch.isfinite(top).all():
        raise FloatingPointError("Non-finite output scores.")
    if targets is None:
        return ids, None
    if not torch.isfinite(gold).all() or not torch.isfinite(lse).all():
        raise ValueError("Missing gold ID or non-finite loss.")
    return ids, lse - gold


@torch.inference_mode()
def generate(w, seq, steps=4, targets=None, *, observe=None):
    """Greedy continuation [batch, steps], optionally with first-token NLL.

    When targets is supplied, return (continuation, nll). Only argmax IDs
    feed the cache. observe, if a list, receives normalized states for audits.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    h, cache = _prefill(w, seq, steps)
    out = torch.empty((len(seq), steps), dtype=torch.long)
    if observe is not None:
        observe.append(h)
    out[:, 0], nll = _predict(w, h, targets)
    for j in range(1, steps):
        h = _step(w, out[:, j - 1], cache, j - 1)
        if observe is not None:
            observe.append(h)
        out[:, j], _ = _predict(w, h)
    return out if targets is None else (out, nll)


@torch.inference_mode()
def score(w, seq, targets=None, control=False):
    """Return flattened (argmax IDs, NLL in nats) for selected positions.

    With control=True, positions 1 through len(line)-2 predict line[2:]
    in input row order. Otherwise the last position in each prompt predicts
    the explicitly supplied target. Omit targets for top IDs alone and None.
    """
    if control and targets is None:
        targets = [int(x) for line in seq for x in line[2:]]
    h, _ = _prefill(w, seq, control=control)
    return _predict(w, h, targets)
