"""Whole-vocabulary argmax intervals for rank-six affine logit updates.

gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -fPIC -shared threshold.c -lm -o threshold_native.so
OMP_NUM_THREADS=2 python threshold.py
"""

import ctypes as ct
from pathlib import Path

import torch

_lib = ct.CDLL(str(Path(__file__).with_name("threshold_native.so").resolve()))
_fun = _lib.intervals6
_fun.restype = None
_fun.argtypes = [ct.c_void_p] * 6 + [ct.c_int64] * 3 + [ct.c_int]


def intervals(z, a, p, target):
    """Return inclusive float32 lower, upper [C,N], with lower > upper if impossible.

    For z[N,V] + t * a[C,N,6] @ p[6,V], finite CPU float32 inputs, t in [0,2].
    The first token index wins ties. The solver works in double precision
    internally. Re-evaluate any selected gain on the actual model, as numerical
    rounding of merged weights or a different GEMM order can change close calls.
    """
    if any(
        t.device.type != "cpu" or t.layout != torch.strided for t in (z, a, p, target)
    ):
        raise ValueError("expected strided CPU tensors")
    if any(t.dtype != torch.float32 for t in (z, a, p)) or target.dtype != torch.long:
        raise TypeError("z, a, p must be float32 and target must be int64")
    n, v = z.shape
    c, n2, h = a.shape
    if n2 != n or h != 6 or p.shape != (6, v) or target.shape != (n,) or v == 0:
        raise ValueError("shapes must be [N,V], [C,N,6], [6,V], [N] with V>0")
    if n and (int(target.min()) < 0 or int(target.max()) >= v):
        raise ValueError("target outside vocabulary")
    lo = z.new_empty((c, n))
    hi = z.new_empty((c, n))
    bufs = [t.resolve_neg().contiguous() for t in (z, a, p, target)] + [lo, hi]
    _fun(*(t.data_ptr() for t in bufs), c, n, v, torch.get_num_threads())
    return lo, hi


def _test():
    torch.set_num_threads(2)
    torch.manual_seed(3511)
    for v in [1, 3, 4, 5, 43, 128]:
        c, n = 9, 15
        z = torch.randint(-3, 4, (v, n)).float().T
        a = torch.randint(-2, 3, (n, c, 6)).float().transpose(0, 1)
        p = torch.randint(-2, 3, (v, 6)).float().T
        y = torch.randint(v, (2 * n,))[::2]
        lo, hi = intervals(z, a, p, y)
        d = a.double() @ p.double()
        for t in torch.linspace(0, 2, 129):
            ref = (z.double() + t.double() * d).argmax(-1) == y
            assert torch.equal((lo <= t) & (t <= hi), ref), (v, t)
    p = torch.zeros(6, 2)
    p[0, 1] = 1
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    a = torch.zeros(1, 4, 6)
    a[0, :2, 0] = 1
    y = torch.tensor([0, 1, 0, 1])
    lo, hi = intervals(z, a, p, y)
    assert hi[0, 0] == 1 and lo[0, 1] == torch.nextafter(
        torch.tensor(1.0), torch.tensor(2.0)
    )
    assert lo[0, 2] == 0 and hi[0, 2] == 2 and lo[0, 3] > hi[0, 3]
    print(
        "threshold: passed exact gains, tie handling, tail columns, non-contiguous tensors"
    )


if __name__ == "__main__":
    _test()
