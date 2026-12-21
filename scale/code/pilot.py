"""Evaluate full-vocabulary target NLL or reference-to-candidate KL, in nats.

gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -shared -fPIC pilot.c -lm -o pilot_native.so
OMP_NUM_THREADS=2 python pilot.py
"""

import ctypes as ct
from pathlib import Path

import torch

_native = ct.CDLL(
    str(Path(__file__).resolve().with_name("pilot_native.so"))
).eval_pilot6
_native.restype = None
_native.argtypes = [ct.c_void_p] * 6 + [ct.c_int64] * 3 + [ct.c_int]


def eval_pilot(z, v, p, s, y):
    """Return FP64 [K,N] for FP32 logits (z + v @ p) * s[...,None].

    Inputs must be CPU tensors. Shapes are z[N,V], v[K,N,6], p[6,V],
    s[K,N], y[N]. The reference v[0] must be zero. y[n] is a target ID for
    NLL or -1 for KL(reference || candidate). All logits must be finite.
    """
    args = (z, v, p, s, y)
    if any(t.device.type != "cpu" or t.layout != torch.strided for t in args):
        raise ValueError("expected strided CPU tensors")
    if any(t.dtype != torch.float32 for t in args[:-1]) or y.dtype != torch.int64:
        raise TypeError("z, v, p, s must be float32 and y must be int64")
    n, vocab = z.shape
    k, nv, width = v.shape
    if (
        k < 1
        or vocab < 1
        or (nv, width) != (n, 6)
        or p.shape != (6, vocab)
        or s.shape != (k, n)
        or y.shape != (n,)
    ):
        raise ValueError("expected shapes [N,V], [K,N,6], [6,V], [K,N], [N]")
    if n and (int(y.min()) < -1 or int(y.max()) >= vocab):
        raise ValueError("invalid target, expected -1 or a vocabulary token")
    if torch.count_nonzero(v[0]).item():
        raise ValueError("v[0] must be zero")
    out = y.new_empty((k, n), dtype=torch.float64)
    tensors = [t.resolve_neg().contiguous() for t in args] + [out]
    _native(*(t.data_ptr() for t in tensors), k, n, vocab, torch.get_num_threads())
    return out


def _test():
    torch.manual_seed(3511)
    torch.set_num_threads(2)
    worst = 0.0
    for V in (1, 7, 8, 31, 512, 513, 4096, 8211, 248320):
        n, k = (3, 6) if V > 10000 else (7, 101)
        z = torch.randn(n, V) * 3
        p = torch.randn(6, V)
        v = torch.randn(k, n, 6)
        v[0].zero_()
        v[1].zero_()
        v[2] *= 1e-5
        s = torch.rand(k, n) * 3
        s[1:3] = s[0]
        y = torch.randint(V, (n,))
        y[0::2] = -1
        y[1] = V - 1
        got = eval_pilot(z, v, p, s, y)
        assert torch.equal(got[0, ::2], torch.zeros_like(got[0, ::2]))
        assert got[1, ::2].abs().max() < 1e-12
        # Exactly match FP32 FMA order before using FP64 log_softmax.
        for j in range(k):
            h = v[j, :, 0:1] * p[0]
            for t in range(1, 6):
                h.addcmul_(v[j, :, t : t + 1], p[t])
            lp = ((z + h) * s[j, :, None]).double().log_softmax(-1)
            if j == 0:
                ref = lp
                prob = lp.exp()
            kl = ((ref - lp) * prob).sum(-1)
            want = torch.where(y < 0, kl, -lp[torch.arange(n), y])
            err = float((got[j] - want).abs().max())
            worst = max(worst, err)
            assert err < 1e-10, (V, j, err)
    print("pilot: max absolute difference versus FP64 log_softmax", worst)


if __name__ == "__main__":
    _test()
