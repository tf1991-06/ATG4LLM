"""Device-aware FP32 Qwen3.5 text blocks for the three-value experiment.

This provides the runner's fastblock interface with right-padded sequences.
Use set_device('cuda') and configure(model_config) before creating batches.
The CPU path follows exactly the same code. ATG_BLOCK_TOKENS bounds the
microbatch working set in padded tokens, independently of the fit batch.
"""
import os

import torch
import torch.nn.functional as F

from generic_block import BlockRunner

_DEVICE = torch.device('cpu')
_RUNNER = None
_TOKEN_LIMIT = 2048
_WINDOW = 8


def set_device(device):
    """Use this device when packaging token IDs and index tensors."""
    global _DEVICE
    dev = torch.device(device)
    if dev.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA device was requested but is unavailable.")
        if dev.index is not None:
            torch.cuda.set_device(dev)
        dev = torch.device('cuda', torch.cuda.current_device())
        # Match the FP32 comparison; avoid TF32 rounding in the projections.
        torch.set_float32_matmul_precision('highest')
    _DEVICE = dev


def configure(cfg):
    """cfg is either config.json or its text_config entry."""
    global _RUNNER, _TOKEN_LIMIT
    _RUNNER = BlockRunner(cfg)
    _TOKEN_LIMIT = int(os.getenv('ATG_BLOCK_TOKENS', '2048'))
    if _TOKEN_LIMIT < 1:
        raise ValueError('ATG_BLOCK_TOKENS must be positive.')


def rms(x):
    eps = _RUNNER.eps if _RUNNER is not None else 1e-6
    return (x.square().mean(-1, keepdim=True) + eps).sqrt()


def norm(x, w):
    eps = _RUNNER.eps if _RUNNER is not None else 1e-6
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (1 + w)


def _padded(lines):
    lengths = [len(row) for row in lines]
    if not lengths or min(lengths) < 1:
        raise ValueError('Empty input sequence.')
    width = max(lengths)
    # The embedding table can contain only tokens used in this run. Therefore
    # pad with an observed token, rather than a new special token. Future
    # positions cannot affect valid states in either causal attention variant.
    ids = torch.tensor([list(row) + [row[-1]]*(width-n)
                        for row, n in zip(lines, lengths)],
                       dtype=torch.long, device=_DEVICE).flatten()
    depth = torch.arange(width, device=_DEVICE).repeat(len(lines))
    return ids, depth, (len(lines), width), lengths


def pack(lines, control=False):
    """Compatibility helper for comparing each valid row to a dense decode."""
    ids, depth, groups, lengths = _padded(lines)
    width = groups[1]
    paths = [list(range(j*width, j*width+n)) for j,n in enumerate(lengths)]
    sel = ([i for path in paths for i in path[1:-1]] if control
           else [path[-1] for path in paths])
    return ids, depth, groups, torch.tensor(sel, dtype=torch.long, device=_DEVICE), paths


def package(lines):
    """Return (flat IDs, depths, (batch,width), final-eight indices, local indices)."""
    ids, depth, groups, lengths = _padded(lines)
    if min(lengths) < _WINDOW:
        raise ValueError('Every sequence needs at least eight valid tokens.')
    b, width = groups
    local = (torch.tensor(lengths, device=_DEVICE)[:,None]
             + torch.arange(-_WINDOW, 0, device=_DEVICE))
    ix = local + torch.arange(b, device=_DEVICE)[:,None]*width
    return ids, depth, groups, ix, local


@torch.no_grad()
def block(x, p, w, terminal=False):
    """Return (MLP down-projection inputs, residual outputs), both flattened.

    On the last layer, compute attention for the entire prefix and only the
    pointwise MLP for the last eight real positions per sequence. The returned
    rows then have layout [batch * 8, features], with no padding.
    """
    run = _RUNNER
    if run is None:
        raise RuntimeError('Call configure(cfg) before block().')
    ids, _, (b, width), ix, local = p
    if x.dtype != torch.float32 or x.shape != (b*width, run.hidden):
        raise ValueError('Expected flat FP32 states [batch * width, hidden].')
    if x.device != ids.device or x.device != w["mlp.down_proj.weight"].device:
        raise ValueError('States, token indices, and layer weights must share a device.')
    if 'self_attn.q_proj.weight' in w:
        attention = run._full
    elif 'linear_attn.in_proj_qkv.weight' in w:
        attention = run._linear
    else:
        raise ValueError('Missing attention projection.')
    rows = _WINDOW if terminal else width
    step = max(1, _TOKEN_LIMIT // width)
    x3 = x.view(b, width, run.hidden)
    v = x.new_empty((b*rows, run.mid))
    h = x.new_empty((b*rows, run.hidden))
    # Keep the token-parallel outputs live for the local solver. Avoid a
    # second, full-size concatenation of either output at the end.
    for j in range(0, b, step):
        k = min(b, j+step)
        y = x3[j:k]
        a = run._norm(y, w['input_layernorm.weight'])
        att = attention(a, w).add_(y)
        del a
        hs = h[j*rows:k*rows]
        vs = v[j*rows:k*rows]
        if terminal:
            inds = (ix[j:k] - j*width).flatten()
            torch.index_select(att.flatten(0,1), 0, inds, out=hs)
        else:
            hs.copy_(att.flatten(0,1))
        del att
        a = run._norm(hs, w['post_attention_layernorm.weight'])
        torch.mm(a, w['mlp.gate_proj.weight'].T, out=vs)
        F.silu(vs, inplace=True)
        vs.mul_(F.linear(a, w['mlp.up_proj.weight']))
        del a
        hs.addmm_(vs, w['mlp.down_proj.weight'].T)
    return v, h
