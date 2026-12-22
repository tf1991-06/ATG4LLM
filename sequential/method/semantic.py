"""CPU reference for the three-scalar F and G sequential updates.

All MLP inputs and hidden states refer to a single frozen decoder block.
Run forward sweeps with torch.inference_mode(). See README.md for ordering.
"""
import math

import torch
import torch.nn.functional as F


TRAIN, CAL, BUF = 64, 112, 32
ALPHA = (.03, .003)
codes = torch.tensor([357, 417, 351, 414])


def rms(x):
    return (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()


class Readout:
    """Frozen tied vocabulary head and final RMSNorm offset."""
    def __init__(self, embed, g):
        self.embed = embed
        self.g = g
        self.u = (embed[codes] * (1 + g)).double()
        self.a = torch.linalg.solve(self.u @ self.u.T, self.u).T.contiguous()


def make_axes(m, reference):
    """Yield Q and R for each layer from reference last-token activations."""
    rng = torch.Generator().manual_seed(302212)
    for h in reference:
        a = h.double()
        a = a / rms(a)
        a -= a.mean(0)
        _, _, vt = torch.linalg.svd(a, full_matrices=False)
        b = vt[:3].clone()
        b *= torch.sign(b[torch.arange(3), b.abs().argmax(1)])[:, None]
        rand = torch.linalg.qr(torch.randn(a.size(1), 3, dtype=torch.double, generator=rng)).Q.T
        u = torch.vstack((m.u, rand.float().double(), b.float().double()))
        q, r = torch.linalg.qr(u.T)
        assert r.diagonal().abs().min() > .1
        yield q.contiguous(), r.contiguous()


def solve_ridge(v, target, coef):
    x = v.double()
    g = x @ x.T
    g.diagonal().add_(coef * g.diagonal().mean())
    return torch.linalg.solve(g, target).T @ x


def inject(m, x, h, y, k):
    t = F.one_hot(y, 4).double() - torch.as_tensor([1. / k if i < k else 0 for i in range(4)])
    scale = .025 * h.double().norm(dim=1, keepdim=True) / (t @ m.a.T).norm(dim=1, keepdim=True)
    return solve_ridge(x, t * scale, .012)


@torch.inference_mode()
def teacher_step(m, i, v, h, sel, y, k):
    """Fit a standalone task at block i. Return new hidden states and coefficients."""
    tr = sel[:TRAIN, -1]
    if i < 23:
        coef = inject(m, v[tr], h[tr], y, k)
    else:
        x = h[tr].double()
        z = x @ m.u.T
        goal = z.mean(1, keepdim=True) + rms(x) * (20 + 6 * (F.one_hot(y, 4).double() - .25))
        coef = solve_ridge(v[tr], goal - z, .003)
    coef = coef.float()
    return h.add_((v @ coef.T) @ m.a.float().T), coef


def initial_weights(m, ax, coef):
    """Convert first-task coefficients to the common basis and dense last layer."""
    w = torch.stack([((ax[i][0].T @ m.a) @ coef[i].double()).float() for i in range(23)])
    return w, m.a.float() @ coef[23]


def encode(gold, raw):
    out = raw.float().contiguous().clone()
    out[:, 0] = (gold.double() + .5 + torch.atan(raw[:, 0] / 4.) / math.pi).float()
    y, a = decode(out)
    assert torch.equal(gold, y) and out.isfinite().all()
    return out, (a - raw).abs().amax(0)


def decode(o):
    assert o.dtype == torch.float32 and o.ndim == 2 and o.shape[1] == 3
    a = o.double()
    y = a[:, 0].floor().long()
    a[:, 0] = 4 * torch.tan(math.pi * (a[:, 0] - y - .5))
    return y, a


def _gram(x):
    # Scale and subtract an anchor before centering the fixed MLP inputs.
    z = x.double()
    scale = z.abs().amax(dim=(-2, -1), keepdim=True)
    z = z / torch.where(scale > 0, scale, 1.)
    z = z - z[:, :1, :]
    z = z - z.mean(dim=1, keepdim=True)
    k = z @ z.mT
    size = torch.linalg.matrix_norm(k, keepdim=True)
    return k / torch.where(size > 0, size, 1.)


def sym(k):
    v = k - k.mean(-1, keepdim=True)
    v = v - v.mean(-2, keepdim=True)
    return v / torch.linalg.matrix_norm(v, keepdim=True).clamp_min(1e-18)


class Area:
    """Heron area in the space of centered, normalized position Gram matrices."""
    def __init__(self, ax, v, h):
        q, self.r = ax
        self.kv = _gram(v)
        x = h.double()
        self.dim = x.shape[-1]
        self.z = x @ q
        self.orth = x @ x.mT - self.z @ self.z.mT

    def value(self, z):
        k = self.orth + z @ z.mT
        scale = (k.diagonal(dim1=-1, dim2=-2) / self.dim + 1.e-6).sqrt()[..., None]
        logits = (z @ self.r[:, :4]) / scale
        kh, kz = sym(k), sym(logits @ logits.mT)
        norm = torch.linalg.matrix_norm
        a, b, c = norm(self.kv - kh), norm(self.kv - kz), norm(kh - kz)
        s = (a + b + c) * .5
        return (s * (s - a) * (s - b) * (s - c)).clamp_min(0).sqrt()

    def jac(self):
        # Central differences on the 8 x 10 projected activations only.
        z = self.z
        d = z.shape[1] * z.shape[2]
        eps = 1e-5
        perturb = torch.eye(d, dtype=z.dtype).view(d, 1, *z.shape[1:]) * eps
        dd = (self.value(z + perturb) - self.value(z - perturb)) / (2 * eps)
        return dd.T.reshape_as(z)


class Mode:
    def __init__(self, m, ax, v, h, k, y, arm):
        assert arm in ('F', 'G')
        assert ((y >= 0) & (y < k) & ((k == 2) | (k == 4))).all()
        self.m, self.y, self.arm = m, y, arm
        self.mask = torch.arange(4) < k[:, None]
        self.q, self.r = ax
        self.x = h.double()
        self.z = self.x @ self.q
        self.tail = self.x[:, -1] - self.z[:, -1] @ self.q.T
        if arm == 'F':
            self.area = Area(ax, v, h)

    def outside(self, x):
        # C and D remain outside the legal set for a binary task.
        norm = (x / rms(x) * (1 + self.m.g)).float()
        logits = norm @ self.m.embed.T
        logits[:, codes] = logits[:, codes].masked_fill(self.mask, -torch.inf)
        ids = logits.argmax(1)
        row = self.m.embed[ids].double() * (1 + self.m.g)
        return row, ids

    def parts(self, z):
        x = self.tail + z[:, -1] @ self.q.T
        scale = rms(x)
        scores = (z[:, -1] @ self.r[:, :4]) / scale
        valid = scores.masked_fill(~self.mask, -torch.inf)
        best = valid.argmax(1)
        rival = valid.scatter(1, self.y[:, None], -torch.inf).argmax(1)
        row, ids = self.outside(x)
        outside = (row * x).sum(1) / scale[:, 0]
        i = torch.arange(len(x))
        gold, top, other = scores[i, self.y], scores[i, best], scores[i, rival]
        aux = self.area.value(z) if self.arm == 'F' else gold
        a = torch.stack([gold - other, aux, top - outside], 1)
        return a, (row, ids, best, rival, scale)

    def value(self):
        return self.parts(self.z)[0]

    def jac(self):
        # Analytic local derivatives with active competitors held fixed.
        val, (row, _, best, rival, s) = self.parts(self.z)
        r = self.r[:, :4].T
        w = torch.stack((r[self.y] - r[rival], r[self.y], r[best] - row @ self.q), 1)
        j = self.z.new_zeros(len(row), 3, *self.z.shape[1:])
        j[:, :, -1] = (w / s[:, None, :] -
                       val[:, :, None] * self.z[:, None, -1] / (self.x.size(2) * s[:, None, :]**2))
        if self.arm == 'F':
            j[:, 1] = self.area.jac()
        return val, j


@torch.inference_mode()
def store3(m, ax, v, h, k, y, arm):
    return encode(y, Mode(m, ax, v, h, k, y, arm).value())


@torch.inference_mode()
def protect(m, ax, v, h, k, old, arm, cal, cap):
    """Return an accepted 10-by-MLP-width correction and local diagnostics."""
    y, goal = decode(old)
    w = Mode(m, ax, v, h, k, y, arm)
    a, j = w.jac()
    x, v = cal.double(), v.double()
    t = v.flatten(0, 1)
    # Apply the projector onto the null space of the calibration rows.
    r = t - (t @ x.T) @ torch.linalg.solve(x @ x.T, x)
    r = r.reshape_as(v)
    g = (j.transpose(2, 3) @ r[:, None]).flatten(2).reshape(len(v) * 3, -1)
    sc = g.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    g /= sc
    gram = g @ g.T
    gram.diagonal().add_(.012)
    target = (goal - a).reshape(-1, 1) / sc
    step = (torch.linalg.solve(gram, target).T @ g).reshape(10, -1)
    step *= min(1., cap / max(float(step.norm()), 1e-20))
    e0 = float(target.norm())
    correction = step.new_zeros(step.shape)
    e1, end = e0, a
    for alpha in (1., .5, .25, .125, .0625, .03125, .015625):
        b = alpha * step
        trial = w.parts(w.z + v @ b.T)[0]
        rem = (trial - goal).reshape(-1, 1) / sc
        if float(rem.norm()) < e1:
            correction, e1, end = b, float(rem.norm()), trial
            break
    assert correction.norm() <= cap + 1.e-9 and e1 <= e0 + 1.e-9
    assert float((x @ correction.T).abs().max()) < 1.e-7
    stats = dict(pre=e0, post=e1, corr=float(correction.norm()), cap=cap,
                 hit_limit=int(correction.norm() >= cap * .9999),
                 lock=float((cal @ correction.float().T).abs().max()))
    for stage, values in [('pre', a), ('post', end)]:
        for name, num in zip(('semantic', 'aux', 'format'), (values - goal).abs().mean(0)):
            stats[stage + '_' + name] = float(num)
    return correction, stats


@torch.inference_mode()
def update(m, ax, W, final, i, v, h, sel, y, k, target, old, arm, counts):
    """Update W or final in place, returning the hidden states for the next block."""
    q = ax[i][0]
    qf = q.float()
    cal, ix = sel[:CAL, -1], sel[CAL:CAL + BUF]
    vo, vc = v[ix], v[cal]
    if i != 23:
        h.add_((v @ W[i].T) @ qf.T)
        proposal = inject(m, vc[:TRAIN], h[cal[:TRAIN]], y, k)
        new = (q.T @ m.a) @ proposal
        proposed = h[ix] + (vo @ new.float().T) @ qf.T
        size = float(new.norm())
    else:
        h.addmm_(v, final.T)
        x = vc.double()
        residual = target.double() - h[cal].double()
        left = torch.linalg.solve(x @ x.T, residual).T
        assert float(((x @ x.T) @ left.T - residual).abs().max()) < 1e-6
        dense = left @ x
        size = float(dense.norm())
        proposed = h[ix] + vo @ dense.float().T
    correction, stats = protect(m, ax[i], vo, proposed, counts, old, arm, vc, ALPHA[int(i == 23)] * size)
    if i != 23:
        step = (new + correction).float()
        W[i].add_(step)
        h.add_((v @ step.T) @ qf.T)
    else:
        step = (dense + q @ correction).float()
        final.add_(step)
        h.addmm_(v, step.T)
    stats.update(proposal=size, actual=float(step.norm()),
                 cal=float((h[cal] - target).abs().max()) if i == 23 else 0.)
    assert stats['actual'] > 0 and stats['lock'] < .001 and stats['cal'] < .02
    return h, stats


@torch.inference_mode()
def standalone(m, x, block, y, k, ax=None, arm=None):
    """Fit one isolated task. Set arm to F or G only for the first task."""
    coef, targets = [], []
    for i in range(24):
        v, h, sel = block(i, x)
        x, c = teacher_step(m, i, v, h, sel, y, k)
        coef.append(c)
        if arm is not None:
            ix = sel[:BUF]
            counts = torch.full_like(y[:BUF], k)
            stored, _ = store3(m, ax[i], v[ix], x[ix], counts, y[:BUF], arm)
            targets.append(stored)
    return torch.stack(coef), x[sel[:CAL, -1]], torch.stack(targets) if targets else None


@torch.inference_mode()
def advance(m, ax, state, x, block, y, k, target, arm, counts, refresh):
    """One forward sweep on a subsequent task, updating the state in place."""
    w, final, memory = state
    assert memory.shape == (24, BUF, 3) and memory.dtype == torch.float32
    records = []
    for i in range(24):
        v, h, sel = block(i, x)
        x, stats = update(m, ax, w, final, i, v, h, sel, y, k, target,
                          memory[i], arm, counts)
        if refresh:
            ix = sel[:BUF // 2]
            labels = y[:BUF // 2]
            stored, _ = store3(m, ax[i], v[ix], x[ix], torch.full_like(labels, k), labels, arm)
            memory[i, BUF // 2:].copy_(stored)
        records.append(stats)
    return x, records
