"""Full-vocabulary NLL and argmax without materializing [C,N,V].

gcc -O3 -mavx2 -mfma -ffast-math -fopenmp -shared -fPIC vocab.c -lm -o vocab_native.so
OMP_NUM_THREADS=2 python vocab.py
"""

import ctypes as ct
from pathlib import Path

import torch

_lib = ct.CDLL(str(Path(__file__).with_name("vocab_native.so").resolve()))
_native = _lib.eval6
_native.restype = None
_native.argtypes = [ct.c_void_p] * 7 + [ct.c_int64] * 3 + [ct.c_int]


def evaluate(z, a, p, scales, target):
    """Return int64 top token IDs and float32 target NLL, both [C,N].

    Inputs are finite CPU float32 tensors z[N,V], a[C,N,6], p[6,V],
    scales[C,N] and int64 target[N]. Ties go to the smallest token ID.
    """
    tensors = (z, a, p, scales, target)
    if any(t.device.type != "cpu" or t.layout != torch.strided for t in tensors):
        raise ValueError("expected strided CPU tensors")
    if (
        any(t.dtype != torch.float32 for t in tensors[:-1])
        or target.dtype != torch.long
    ):
        raise TypeError("z,a,p,scales must be float32 and target must be int64")
    n, v = z.shape
    c, n2, h = a.shape
    if (
        not 0 < v <= 2147483647
        or n2 != n
        or h != 6
        or p.shape != (6, v)
        or scales.shape != (c, n)
        or target.shape != (n,)
    ):
        raise ValueError("expected [N,V], [C,N,6], [6,V], [C,N], [N]")
    if n and (int(target.min()) < 0 or int(target.max()) >= v):
        raise ValueError("target outside vocabulary")
    top = target.new_empty((c, n))
    nll = z.new_empty((c, n))
    data = [t.resolve_neg().contiguous() for t in tensors] + [top, nll]
    _native(*(t.data_ptr() for t in data), c, n, v, torch.get_num_threads())
    return top, nll


def _test():
    torch.set_num_threads(2)
    torch.manual_seed(3511)
    worst = 0.0
    for v in [1, 2, 7, 8, 13, 4096, 8197, 248320]:
        n, c = (3, 2) if v > 10000 else (7, 15)
        z = torch.randn(v, n).T
        a = torch.randn(n, c, 6).transpose(0, 1)
        p = torch.randn(v, 6).T
        s = torch.randn(n, c).T
        y = torch.randint(v, (2 * n,))[::2]
        y[0] = v - 1
        top, nll = evaluate(z, a, p, s, y)
        logits = (z[None] + a @ p) * s[:, :, None]
        assert torch.equal(top, logits.argmax(-1)), v
        expected = -logits.double().log_softmax(-1)[:, torch.arange(n), y]
        err = float((expected - nll.double()).abs().max())
        worst = max(err, worst)
        assert err < 1e-4, (v, err)
    v = 8199
    z = torch.zeros(2, v)
    z[:, [7, 8, 205, 4096, v - 1]] = 20
    a = torch.zeros(1, 2, 6)
    p = torch.ones(6, v)
    s = torch.tensor([[1.0, 0.0]])
    top, nll = evaluate(z, a, p, s, torch.tensor([8, 3]))
    assert top.tolist() == [[7, 0]]
    print(
        "vocab: first argmax, non-contiguous inputs and NLL passed; max |error|", worst
    )


if __name__ == "__main__":
    _test()
