"""Paired 95% percentile intervals, resampling sentences rather than tokens."""

import numpy as np


def compare(yes, no, seed=20261221, transform="mean"):
    """Return ATG-on minus ATG-off. Input rows must match in sentence order.

    With 'mean', values are per-sentence rates in the caller's units.
    With 'ppl', values are mean natural-log losses per sentence. The
    sentence-averaged loss of each condition is exponentiated separately.
    """
    yes, no = (np.asarray(x, dtype=np.float64) for x in (yes, no))
    if yes.ndim != 1 or no.shape != yes.shape or not yes.size:
        raise ValueError("Expected two nonempty 1-D arrays of equal length")
    if not (np.isfinite(yes).all() and np.isfinite(no).all()):
        raise ValueError("All sentence values must be finite")
    if transform not in ("mean", "ppl"):
        raise ValueError("transform must be 'mean' or 'ppl'")

    def diff(a, b):
        if transform == "ppl":
            return np.exp(a.mean(axis=-1)) - np.exp(b.mean(axis=-1))
        return (a - b).mean(axis=-1)

    rng = np.random.default_rng(seed)
    draws = np.empty(5000)
    for start in range(0, len(draws), 100):
        ix = rng.integers(0, yes.size, size=(100, yes.size))
        draws[start : start + 100] = diff(yes[ix], no[ix])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(diff=float(diff(yes, no)), lo=float(lo), hi=float(hi))


if __name__ == "__main__":
    assert compare([1, 2, 4], [0, 1, 3]) == dict(diff=1.0, lo=1.0, hi=1.0)
    losses = np.log([1.0, 9.0])
    assert np.isclose(compare(losses, [0.0, 0.0], transform="ppl")["diff"], 2.0)
    assert compare(losses, losses, transform="ppl") == dict(diff=0.0, lo=0.0, hi=0.0)
    print("Paired bootstrap self-test passed.")
