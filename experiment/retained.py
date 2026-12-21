"""Conditional preservation of the initially correct next-token predictions."""

import numpy as np

from aggregate import R, getpair, read, save


def analyze():
    z = np.load(R / "ptb_tokens.npz")
    names = z["names"].tolist()
    stats = []
    rng = np.random.default_rng(20261221)
    samples = rng.integers(0, 256, (5000, 256))
    for label, sl in [("new", slice(0, 4096)), ("previous", slice(4096, 8192))]:
        orig = z["pred"][0, sl]
        labels = z["correct"][sl]
        ok = orig == labels
        totals = ok.reshape(256, 16).sum(1)
        for condition in ["primary", "same_gain_equal", "230", "same_gain", "seed3511"]:
            a, b = getpair(condition) if condition != "seed3511" else getpair("primary", 3511)
            good = lambda k: (
                ((z["pred"][names.index(k), sl] == labels) & ok).reshape(256, 16).sum(1)
            )
            y, x = good(b), good(a)
            delta = 100 * (y - x)[samples].sum(1) / totals[samples].sum(1)
            lo, hi = np.percentile(delta, [2.5, 97.5])
            stats.append(
                dict(
                    part=label,
                    criterion=condition,
                    eligible=int(ok.sum()),
                    off_num=int(x.sum()),
                    on_num=int(y.sum()),
                    off=100 * x.sum() / ok.sum(),
                    on=100 * y.sum() / ok.sum(),
                    delta=100 * (y.sum() - x.sum()) / ok.sum(),
                    lo=lo,
                    hi=hi,
                )
            )
    save("retained_correct", stats)
    data = np.load(R / "sweep_tokens.npz")
    orig = z["pred"][0, :4096]
    gold = z["correct"][:4096]
    good = orig == gold
    gain = ((data["top"] == gold) & good).sum(1).reshape(-1, 2)
    sweep = read("matched_sweep")
    for q, vals in zip(sweep, gain):
        q["keep0"] = 100 * vals[0] / good.sum()
        q["keep1"] = 100 * vals[1] / good.sum()
    save("controlled", sweep)


if __name__ == "__main__":
    analyze()
