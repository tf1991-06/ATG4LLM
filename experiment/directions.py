"""Direct updates on Qwen's existing final down projection. CPU, no autograd."""

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from fit import unit
from tasks import OUT, params


def local_targets(y, logits):
    # Label correction uses the centered class distribution and softened competitors.
    r = y - ((logits / 2).softmax(1) - 1 / y.size(1))
    other = (logits.masked_fill(y.bool(), -torch.inf) / 2).softmax(1)
    return y - 0.12 * other + 0.12 * r


def price_blocks(x, h, y):
    """Empirical ATG proxy: lengths on normalized Gram sphere, scale from participation."""
    n = len(x)

    def gram(u):
        v = u - u.mean(-2, keepdim=True)
        a = v @ v.transpose(-1, -2)
        r = a.diagonal(dim1=-1, dim2=-2).sum(-1).square() / a.square().sum((-1, -2)).clamp_min(
            1e-20
        )
        return unit(a.flatten(-2)), r

    a, r = gram(x.reshape(n, -1, 128).transpose(0, 1))
    b, _ = gram(h)
    c, _ = gram(y)
    d = ((a - b).norm(dim=1) + (a - c).norm(dim=1) + (b - c).norm()) * 0.5
    cost = d * r.clamp_min(2).log2()
    return dict(half=d.tolist(), r=r.tolist(), cost=cost.tolist())


def solve(inp, t, scale, ridge=0.003, nt=None):
    n = len(t) if nt is None else nt
    x = inp.double() * scale
    rho = ridge * float(x[:n].square().sum() / n)
    m = x @ x.T
    m.diagonal().add_(rho)
    L = torch.linalg.cholesky(m)
    b = F.pad(t.double(), (0, 0, 0, len(x) - len(t)))
    w = torch.cholesky_solve(b, L)
    return ((w.T @ x) * scale).float()


def write_recipe(tag, parts):
    save_file(
        {k: a.contiguous() for k, a in zip(("read|a", "read|b"), parts)},
        str(OUT / (tag + "_D.safetensors")),
    )


def recipe(tag):
    if tag == "base":
        return {}
    f = params("plain_local")
    if tag != "plain_local":
        f.update(params(tag + "_D"))
    return f
