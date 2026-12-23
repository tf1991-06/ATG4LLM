"""Directional extension of the Gram half-perimeter, evaluated in float64.

Positions are the second axis.  Each batch element is one protection passage.
The functions use only local forward states, without target labels or gradients.
"""
import math

import torch


def _feature(x):
    if x.ndim != 3 or min(x.shape) == 0 or not x.is_floating_point():
        raise ValueError("Expected a real floating tensor [passages, positions, features]")
    x = x.double()
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite features")
    # A passage's overall scale cancels from both the normalized Gram and
    # the final trace constraint. Normalize before taking any squares.
    scale = x.abs().amax(dim=(-2, -1), keepdim=True)
    return x / torch.where(scale > 0, scale, 1.0)


def _gram(x):
    z = _feature(x)
    # Subtract an anchor before centering so that constant rows vanish exactly.
    z = z - z[:, :1, :]
    z = z - z.mean(dim=1, keepdim=True)
    k = z @ z.mT
    size = torch.linalg.matrix_norm(k, keepdim=True)
    return k / torch.where(size > 0, size, 1.0)


def _edge(a, b):
    e = a - b
    d = torch.linalg.matrix_norm(e, keepdim=True)
    # This form avoids dividing E^T E by a zero norm on a collapsed edge.
    return (e.mT @ e) / torch.where(d > 0, 2.0 * d, 1.0)


@torch.no_grad()
def geometry(V, H, Z):
    """Return half-perimeter h, log participation ell and PSD edge matrices.

    For a zero centered Gram we use the zero matrix and the participation
    floor of two.  For unit Frobenius norm K, participation = trace(K)^2.
    """
    if V.shape[:2] != H.shape[:2] or V.shape[:2] != Z.shape[:2]:
        raise ValueError("Passage counts and positions must match")
    v, h, z = map(_gram, (V, H, Z))
    vh, vz, hz = _edge(v, h), _edge(v, z), _edge(h, z)
    M = vh + vz + hz
    half = M.diagonal(dim1=-2, dim2=-1).sum(-1)
    ell = v.diagonal(dim1=-2, dim2=-1).sum(-1).square().clamp_min(2.0).log2()
    return {"h": half, "ell": ell, "vh": vh, "vz": vz, "hz": hz, "M": M}


@torch.no_grad()
def metric(M, V, mode="protect", strength=1.0, perm=None):
    """Construct a positive-definite weight over positions for each passage.

    'protect' emphasizes differences between representations. 'agree' gives
    priority to directions on which the representations agree. If perm is a
    [passages, positions] long tensor, both matrix axes are permuted while
    V stays fixed. The eigenvalues are then unchanged up to the final scalar.

    trace(V^T P V) = ||V||_F^2 holds separately for every passage. This fixes
    the trace of its contribution to the ridge matrix, not the loss for any
    particular fitted B. A zero feature matrix or collapsed M returns I.
    """
    if mode not in ("protect", "agree"):
        raise ValueError("Unknown metric mode")
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("strength must be finite and nonnegative")
    v = _feature(V)
    n, length, _ = v.shape
    if M.shape != (n, length, length) or not torch.isfinite(M).all():
        raise ValueError("Expected finite [passages, positions, positions] matrix")
    M = M.double()
    if perm is not None:
        if perm.shape != (n, length) or perm.dtype != torch.long:
            raise ValueError("perm must be a [passages, positions] long tensor")
        if not torch.equal(
            perm.sort(-1).values, torch.arange(length, device=M.device).expand(n, -1)
        ):
            raise ValueError("Each row of perm must be a permutation of positions")
        batch = torch.arange(n, device=M.device)[:, None, None]
        M = M[batch, perm[:, :, None], perm[:, None, :]]
    eye = torch.eye(length, dtype=M.dtype, device=M.device).expand(n, -1, -1)
    tr = M.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
    # Round-off between equivalent normalized Grams carries no direction.
    valid = tr > 64.0 * torch.finfo(M.dtype).eps
    d = M / torch.where(valid, tr / length, 1.0)
    p = eye + strength * d
    if mode == "agree":
        p = torch.cholesky_inverse(torch.linalg.cholesky(p))
    energy = v.square().sum(dim=(-2, -1), keepdim=True)
    weighted = (v * (p @ v)).sum(dim=(-2, -1), keepdim=True)
    scaled = p * (energy / torch.where(weighted > 0, weighted, 1.0))
    return torch.where((energy > 0) & valid, scaled, eye)
