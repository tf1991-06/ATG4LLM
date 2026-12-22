"""Paired, class-stratified resampling with shared item and training-draw weights."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse, csv, itertools, math
import numpy as np

HERE = Path(__file__).resolve().parent
NCLASS = {'S': 2, 'N': 4, 'Q': 4}
ORDERS = ('SNQ', 'NQS', 'QSN')
METHODS = 'ABCDE'
SEED = 22122603


def save(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def weights(labels, B, rng):
    """Row 0 is the observed data. The next B rows resample within class."""
    out = np.ones((B + 1, len(labels)))
    for c in np.unique(labels):
        ids = np.flatnonzero(labels == c)
        n = len(ids)
        out[1:, ids] = rng.multinomial(n, np.full(n, 1/n), B)
    return out


def exact(delta, labels, n_units):
    """Exact acquisition bootstrap (up to floating-point error).

    delta[t] is the integer difference in correct counts at every training
    draw and item, summed over occurrences of that task as the current task.
    Each resampled draw count vector determines a discrete distribution of
    per-item contributions within each class. Convolve its IID powers.
    """
    nd = len(next(iter(delta.values())))
    pmf = np.zeros(2*n_units + 1)
    # Group the nd**nd equiprobable block samples by their multiplicities.
    for ids in itertools.combinations_with_replacement(range(nd), nd):
        b = np.bincount(ids, minlength=nd)
        p = math.factorial(nd) / (nd**nd * math.prod(math.factorial(i) for i in b))
        offset, width, polys = 0, 1, []
        for t, x in delta.items():
            values = b @ x
            for c in np.unique(labels[t]):
                part = values[labels[t] == c]
                n = len(part)
                offset += n * int(part.min())
                h = np.bincount(part - part.min()) / n
                width += n * (len(h) - 1)
                if len(h) > 1:
                    polys.append((h, n))
        size = 1 << (width-1).bit_length()
        coeff = np.ones(1 + size//2, dtype=complex)
        for h, n in polys:
            coeff *= np.fft.rfft(h, n=size)**n
        mass = np.fft.irfft(coeff, n=size)[:width]
        if abs(mass.sum()-1) > 1e-8 or mass.min() < -1e-9:
            raise ArithmeticError('unstable convolution')
        mass = np.maximum(mass, 0.)
        pmf[n_units+offset:n_units+offset+width] += p * mass / mass.sum()
    mean = sum(x.sum() for x in delta.values())
    if abs(pmf.sum()-1) > 1e-8 or abs(np.arange(-n_units, n_units+1) @ pmf - mean) > 1e-6:
        raise ArithmeticError('incorrect probability mass or weighted mean')
    return pmf


def limits(samples, confidence):
    tail = (1-confidence)/2
    valid = samples[np.isfinite(samples)]
    if not len(valid):
        return np.nan, np.nan
    return tuple(np.quantile(valid, [tail, 1-tail]))


PAIRS = ('DA', 'DB', 'DC', 'EA', 'EB', 'EC', 'ED', 'BA', 'CA', 'CB')
NEW = ('new_full', 'new_choice')
LAYERS = (8, 16, 23)
PROBES = ('before', 'after', 'ret')
OLD = ('full0', 'full1', 'choice0', 'choice1')
FIELDS = NEW + ('before', 'after', 'drop', 'ret') + tuple(
    f'{m}{l}' for m in ('ret', 'before', 'after') for l in LAYERS
) + ('full0', 'full1', 'ret_full', 'choice0', 'choice1', 'ret_choice')
SHAPES = {**dict.fromkeys(NEW, (2,128)), **dict.fromkeys(PROBES[:2], (3,192)),
          **dict.fromkeys(OLD, (192,))}


def load_path(scores, d, order):
    bundle = []
    for m in METHODS:
        path = Path(scores) / f'd{d}_{order}_{m}.npz'
        with np.load(path, allow_pickle=False) as src:
            z = {}
            for key, shape in SHAPES.items():
                x = src[key]
                if x.shape != shape or not np.isin(x, [0,1]).all():
                    raise ValueError(f'expected binary {key} of shape {shape} in {path}')
                z[key] = x.astype(bool)
                if bundle and key in ('before','full0','choice0') and not np.array_equal(z[key], bundle[0][key]):
                    raise ValueError(f'initial correctness differs for {key} in {path}')
        bundle.append(z)
    return {k:np.stack([a[k] for a in bundle]) for k in SHAPES}


def path_estimates(x, order, old_w, new_w):
    """Rows = original plus bootstrap. Each conditional rate uses its own denominator."""
    def fraction(num, den):
        return np.divide(100*num, den, out=np.full(den.shape,np.nan), where=den>0)

    def old(values):
        return (old_w @ values.reshape(-1,192).T).reshape(len(old_w), *values.shape[:-1])

    res = {key:sum(new_w[task] @ x[key][:,i].T for i,task in enumerate(order[1:])) * (50/128)
           for key in NEW}
    init, final = old(x['before']), old(x['after'])
    ret = fraction(old(x['before'] & x['after']), init)
    for key, val in zip(PROBES, (100*init/192, 100*final/192, ret)):
        res[key] = val.mean(axis=-1)
        for j,l in enumerate(LAYERS):
            res[f'{key}{l}'] = val[:,:,j]
    res['drop'] = res['before'] - res['after']
    for name in ('full','choice'):
        a,b = x[name+'0'],x[name+'1']
        hit = old(a)
        res[name+'0'] = 100*hit/192
        res[name+'1'] = 100*old(b)/192
        res['ret_'+name] = fraction(old(a & b),hit)
    out = np.stack([res[f] for f in FIELDS], axis=-1)
    if not np.isfinite(out[0]).all():
        raise ValueError(f'No initially correct items in an observed stratum of {order}')
    return out
