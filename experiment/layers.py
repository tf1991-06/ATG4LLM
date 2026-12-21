"""Layer primitives for the common local pass."""

import torch

EPS = 1e-6


def _rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


def norm(x, weight):
    """Qwen3_5's ordinary RMSNorm parameters represent offsets from one."""
    return _rms(x) * (1.0 + weight)


def _delta(q, k, v, beta, g):
    """Single chunk, zero initial memory. Solve only the live T x T block.

    For each head, let a[i,j] be the decay between j and i. An innovation
    u[i] equals beta[i] times the value minus its prediction using earlier
    innovations. Hence (I + L) u = beta * v, with
    L[i,j] = a[i,j] * beta[i] * dot(k[i], k[j]) for j < i.
    """

    def normalized(a):
        return a * torch.rsqrt(a.square().sum(-1, keepdim=True) + EPS)

    q = normalized(q).transpose(1, 2) * (q.shape[-1] ** -0.5)
    k = normalized(k).transpose(1, 2)
    v = v.transpose(1, 2)
    beta = beta.transpose(1, 2).unsqueeze(-1)
    g = g.transpose(1, 2).cumsum(-1)
    # Mask the noncausal triangle before exponentiation to avoid overflow.
    decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp_().tril_()
    kt = k.transpose(-1, -2)
    lower = ((k * beta) @ kt) * decay
    u = torch.linalg.solve_triangular(lower, beta * v, upper=False, unitriangular=True)
    return (((q @ kt) * decay) @ u).transpose(1, 2)
