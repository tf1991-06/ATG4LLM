"""Offline analysis of the seven three-value conditions using paired item scores."""
import csv
import itertools
import math
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
NCLASS = {"S": 2, "N": 4, "Q": 4}
ORDERS = ("SNQ", "NQS", "QSN")
DRAWS = 3
METHODS = "ABCDEFG"
PRIMARY = ("FG", "FC", "FD", "FE")
PAIRS = PRIMARY + ("FA", "FB", "GA", "GB", "GC", "GD", "GE",
                   "DA", "DB", "DC", "EA", "EB", "EC", "ED", "BA", "CA", "CB")
NEW = ("new_full", "new_choice")
PROBES = ("before", "after", "ret")
LAYERS = (8, 16, 23)
OLD = ("full0", "full1", "choice0", "choice1")
SHAPES = {**dict.fromkeys(NEW, (2, 128)), **dict.fromkeys(PROBES[:2], (3, 192)),
          **dict.fromkeys(OLD, (192,))}
FIELDS = (*NEW, "before", "after", "ret", "ret_full", "ret_choice")
SEED = 22122603
REPS = 10_000


def read_scores():
    rows = {}
    with (ROOT / "scores.csv").open(encoding="ascii", newline="") as f:
        for order, draw, method, metric, bits in list(csv.reader(f))[1:]:
            key = order, int(draw), method, metric
            if key in rows:
                raise ValueError(f"duplicate row {key}")
            packed = np.frombuffer(bytes.fromhex(bits), dtype=np.uint8)
            row = np.unpackbits(packed, bitorder="big").reshape(SHAPES[metric])
            rows[key] = row.astype(bool)
    data = {}
    for order, draw in itertools.product(ORDERS, range(DRAWS)):
        x = {k: np.stack([rows.pop((order, draw, m, k)) for m in METHODS]) for k in SHAPES}
        for initial in ("before", "full0", "choice0"):
            if not (x[initial] == x[initial][0]).all():
                raise ValueError("unmatched stage-one scores")
        data[order, draw] = x
    if rows:
        raise ValueError("unexpected rows")
    return data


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


def path_estimates(x, order, old_w, new_w):
    """Each probe and path has its own number of initially correct items."""
    def count(a):
        return (old_w @ a.reshape(-1, 192).T).reshape(len(old_w), *a.shape[:-1])

    def retention(a, b):
        return 100 * count(a & b) / count(a)

    val = {key: sum(new_w[t] @ x[key][:, i].T for i, t in enumerate(order[1:])) * (50 / 128)
           for key in NEW}
    val["before"] = (100 * count(x["before"]) / 192).mean(axis=-1)
    val["after"] = (100 * count(x["after"]) / 192).mean(axis=-1)
    val["ret"] = retention(x["before"], x["after"]).mean(axis=-1)
    for mode in ("full", "choice"):
        val["ret_" + mode] = retention(x[mode + "0"], x[mode + "1"])
    return np.stack([val[k] for k in FIELDS], axis=-1)


def resample(data):
    """Pair all methods, layers and draws at the item level. Keep the task orders fixed."""
    rng = np.random.default_rng(SEED)
    block = np.vstack((np.ones(DRAWS), rng.multinomial(DRAWS, np.full(DRAWS, 1 / DRAWS), REPS)))
    labels = {t: np.arange(128) % k for t, k in NCLASS.items()}
    new_w = {t: weights(y, REPS, rng) for t, y in labels.items()}
    # Count each task's two appearances as a newly learned task for the exact check.
    new = {mode: {t: np.zeros((DRAWS, len(METHODS), 128), np.int64) for t in labels}
           for mode in NEW}
    routes = []
    pooled = np.zeros((REPS + 1, len(METHODS), len(FIELDS)))
    for order in ORDERS:
        old_w = weights(np.arange(192) % NCLASS[order[0]], REPS, rng)
        for d in range(DRAWS):
            x = data[order, d]
            for a, t in enumerate(order[1:]):
                for mode in NEW:
                    new[mode][t][d] += x[mode][:, a]
            values = path_estimates(x, order, old_w, new_w)
            routes.append(values[0])
            pooled += values * block[:, d, None, None]
    pooled /= len(routes)
    if not np.isfinite(pooled).all():
        raise ArithmeticError("undefined retention in a resample")
    np.testing.assert_allclose(pooled[0], np.mean(routes, axis=0), atol=1e-11, rtol=0)
    return pooled, np.stack(routes), new, labels


def analyze(data):
    pooled, routes, new, labels = resample(data)
    summary = [dict(method=m, **dict(zip(FIELDS, values))) for m, values in zip(METHODS, pooled[0])]
    acquisition, primary = [], []
    n = len(data) * 2 * 128
    for pair in PAIRS:
        m, ref = pair
        i, j = METHODS.index(m), METHODS.index(ref)
        matched = True
        for k, mode in enumerate(NEW):
            delta = {t: z[:, i] - z[:, j] for t, z in new[mode].items()}
            pmf = exact(delta, labels, n)
            l, h = 100 * (np.searchsorted(np.cumsum(pmf) + 1e-12, [.05, .95]) - n) / n
            diff = pooled[:, i, k] - pooled[:, j, k]
            lo, hi = limits(diff[1:], .90)
            np.testing.assert_allclose(diff[0], 100 * sum(a.sum() for a in delta.values()) / n,
                                       rtol=0, atol=1e-9)
            ok = min(lo, l) >= -1 - 1e-12 and max(hi, h) <= 1 + 1e-12
            matched &= ok
            mismatches = sum(np.count_nonzero(x[mode][i] ^ x[mode][j]) for x in data.values())
            acquisition.append(dict(method=m, ref=ref, metric=mode, diff=diff[0], lo90=lo, hi90=hi,
                                    exact_lo90=l, exact_hi90=h, equiv=int(ok), mismatches=mismatches))
        if pair not in PRIMARY:
            continue
        k = FIELDS.index("ret")
        diff = pooled[:, i, k] - pooled[:, j, k]
        lo, hi = limits(diff[1:], 1 - .05 / len(PRIMARY))
        gap = routes[:, i, k] - routes[:, j, k]
        u, v = (np.concatenate([x["after"][t][x["before"][t]] for x in data.values()])
                for t in (i, j))
        primary.append(dict(method=m, ref=ref, diff=diff[0], lo_adj=lo, hi_adj=hi,
                            matched=int(matched), wins=(gap > 1e-10).sum(),
                            ties=(abs(gap) <= 1e-10).sum(), losses=(gap < -1e-10).sum(),
                            eligible=len(u), kept_both=(u & v).sum(), only_method=(u & ~v).sum(),
                            only_ref=(~u & v).sum(), lost_both=(~u & ~v).sum()))
    return {"summary": summary, "primary": primary, "acquisition": acquisition}


def check(name, actual):
    with (ROOT / f"{name}.csv").open(encoding="ascii", newline="") as f:
        reference = list(csv.DictReader(f))
    for row, expected in zip(actual, reference, strict=True):
        if row.keys() != expected.keys():
            raise ValueError(f"{name} columns differ")
        for field, value in row.items():
            if isinstance(value, str):
                if value != expected[field]:
                    raise ValueError(f"{name} key mismatch for {field}")
            else:
                np.testing.assert_allclose(value, float(expected[field]), rtol=0, atol=1e-6,
                                           err_msg=f"{name} mismatch for {field}")


def main():
    tables = analyze(read_scores())
    for name, table in tables.items():
        check(name, table)
    print("Method", *FIELDS)
    for row in tables["summary"]:
        print(row["method"], *(f"{row[k]:.4f}" for k in FIELDS))
    acq = tables["acquisition"]
    print(f"Acquisition checks passed {sum(x['equiv'] for x in acq)}/{len(acq)}")
    for row in tables["primary"]:
        print("{method}-{ref} {diff:+.4f} [{lo_adj:+.4f}, {hi_adj:+.4f}], "
              "matched={matched}, wins/ties/losses={wins}/{ties}/{losses}".format(**row))
    print("All three reference tables reproduced.")


if __name__ == "__main__":
    main()
