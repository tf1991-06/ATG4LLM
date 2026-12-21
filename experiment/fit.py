"""Forward-only local statistics on existing Qwen weights. Run in the package root."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from engine import ROOT, D, E, G, P, loadlayer, prefix, readkey

LAST = prefix(23) + D


def unit(x):
    return F.normalize(x, dim=-1, eps=1.0e-12)


def center(x):
    return x - x.mean(0, keepdim=True)


def std(x):
    return x.square().mean(0, keepdim=True).sqrt().clamp_min(1.0e-8)


def whiten(x, lamb=0.08):
    a = center(x.double())
    m = a @ a.T
    d, v = torch.linalg.eigh(m)
    r = lamb * m.diag().mean().clamp_min(1.0e-12)
    return ((v * (d.clamp_min(0) + r).rsqrt()) @ (v.T @ a)).float()


fast = None
if os.environ.get("FAST") == "1":
    import ctypes as ct

    fast = ct.CDLL(str(Path("rounding.so").resolve())).addstep
    fast.argtypes = [ct.c_void_p] * 3 + [ct.c_size_t]
    fast.restype = None


def change(w, d, track=None):
    # Round a nonzero step that is smaller than half a float32 spacing in
    # the direction of that step. A true zero step remains zero.
    if (
        fast is not None
        and track is None
        and w.is_contiguous()
        and d.is_contiguous()
        and w.dtype == d.dtype == torch.float32
        and w.shape == d.shape
    ):
        z = torch.empty_like(w)
        fast(w.data_ptr(), d.data_ptr(), z.data_ptr(), w.numel())
        return z
    z = w + d
    tie = (z == w) & (d != 0)
    if track is not None:
        track.append(int(tie.sum()))
    if tie.any():
        # valid because a tie means |d| << |w| in these tensors
        z = torch.where(tie, torch.nextafter(w, torch.copysign(torch.tensor(torch.inf), d)), z)
    return z


def add(w, K, f, track=None):
    if K + "|a" in f:
        d = f[K + "|a"] @ f[K + "|b"]
    elif K + "|d" in f:
        d = f[K + "|d"]
        if K.endswith("conv1d.weight"):
            d = d - 1.5e-5 * w
    else:
        d = None
    z = w if d is None else change(w, d, track)
    if K == LAST and "read|a" in f:
        q = f["read|a"] @ f["read|b"]
        z = z + q
        # If two separately rounded steps return to the original weight,
        # apply directed rounding to their actual sum, preserving exact zero.
        if d is not None:
            back = z == w
            if back.any():
                z[back] = change(w[back], d[back] + q[back], track)
    return z


class Emb:
    def __init__(self, f):
        self.f = f

    def __getitem__(self, i):
        with safe_open(ROOT, framework="pt") as db:
            w = db.get_tensor(E)[i].float()
        if E + "|a" in self.f:
            w = change(w, self.f[E + "|a"][i] @ self.f[E + "|b"])
        return w


class Weights:
    def __init__(self, f):
        self.f = f
        self.layer = -1

    def __getitem__(self, k):
        if k == E:
            return Emb(self.f)
        if k == G:
            return add(readkey(G), G, self.f)
        i = int(k[len(P + "layers.") :].split(".")[0])
        if self.layer != i:
            self.w = {prefix(i) + n: add(w, prefix(i) + n, self.f) for n, w in loadlayer(i).items()}
            self.layer = i
        return self.w[k]


class Trace:
    def __init__(self, idx, steps, y):
        self.pos = torch.tensor([i for v in idx for i in v[-steps:]])
        self.hist = torch.tensor(
            [v[j - 3 : j + 1] for v in idx for j in range(len(v) - steps, len(v))]
        )
        self.labels, c = torch.unique(y, return_inverse=True)
        self.y = F.one_hot(c).float()
        self.pool = self.y.T / self.y.sum(0)[:, None]
        self.k = len(self.labels)
        self.I = torch.eye(self.k)
        self.f = {}
        self.log = []

    def layer(self, i, t):
        self.i = i
        self.t = t
        self.names = {id(v): k for k, v in t.items()}
        self.cache = {}

    def save(self, name, w, a, b, step):
        key = prefix(self.i) + name
        scale = (
            step
            * float(w.norm())
            / max(1.0e-12, float(((a.T @ a) * (b @ b.T)).sum().clamp_min(0).sqrt()))
        )
        self.f[key + "|a"] = (scale * a).contiguous()
        self.f[key + "|b"] = b.contiguous()
        self.log.append(dict(key=key, step=step))

    def keep(self, w, x, z):
        key = self.names[id(w)]
        u = x[self.pos]
        v = z[self.pos]
        # Only reuse a whitening result when the identical input is still alive.
        if id(x) not in self.cache:
            self.cache[id(x)] = (x, self.pool @ whiten(u))
        _, b = self.cache[id(x)]
        post = center(self.pool @ v)
        h = unit(post)
        sim = h @ h.T
        neg = (3 * sim.masked_fill(self.I.bool(), -torch.inf)).softmax(1)
        diff = post - neg @ post
        y = torch.tanh(diff / std(diff))
        f = 0.65 * torch.tanh(post / std(post))
        r = y - f
        # Contrastive Hebbian term and bounded local residual.
        a = (y + 0.3 * r) * std(diff)
        self.save(key, w, a.T, b, 0.0015)

    def balance(self, name, x):
        # Keep small parameters stable with channel energy homeostasis.
        v = x[self.pos].reshape(len(self.pos), -1, x.shape[-1]).square().mean(1).sqrt()
        c = self.pool @ v
        between = center(c).square().mean(0).sqrt() / (c.mean(0) + 1.0e-8)
        mag = v.square().mean(0).sqrt().clamp_min(1.0e-10).log()
        drift = (mag.mean() - mag + 0.25 * (between - between.mean())).tanh()
        key = prefix(self.i) + name if self.i < 24 else G
        self.f[key + "|d"] = 0.00035 * drift

    def conv(self, mix, kern):
        v = mix[self.hist].transpose(1, 2)
        z = (v * kern).sum(-1)
        vs = (self.pool @ v.flatten(1)).reshape(self.k, -1, 4)
        response = center(self.pool @ z)
        a = center(vs) / std(center(vs))
        b = response / std(response)
        h = (a * b[:, :, None]).mean(0)
        key = prefix(self.i) + "linear_attn.conv1d.weight"
        self.f[key + "|d"] = (h * (0.0015 * kern.norm() / h.norm())).unsqueeze(1)

    def embedding(self, h):
        # Positive vs softened competing words. Temperature keeps even low-probability
        # vocabulary rows in the contrast. The input lookup and output are tied.
        a = self.pool @ h
        scores = []
        for i in range(0, 248320, 8192):
            scores.append(F.linear(a, Emb({})[i : i + 8192]))
        scores = torch.cat(scores, 1)
        neg = unit((scores / 4).softmax(1))
        corr = -0.55 * neg
        corr[torch.arange(self.k), self.labels] += 1
        rr = self.I - (scores[:, self.labels].softmax(-1) - 1 / self.k)
        corr[:, self.labels] += 0.18 * rr
        b = self.pool @ whiten(h)
        # Normalize for a small logit change (approximately 0.40 on the class mean).
        b = b / (a * b).sum(1, keepdim=True).clamp_min(1.0e-4)
        self.f[E + "|a"] = corr.T.contiguous()
        self.f[E + "|b"] = 0.40 * b
