"""Paired numerical analysis of the frozen signal panel. Only NumPy is required."""
import argparse
import csv
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

HALF = 'half_perimeter'
ORIENTED = 'oriented_excess'
N = 256


def resample(n=N, repeats=10000):
    """Row zero is the original panel. Share all bootstrap weights across methods."""
    rng = np.random.default_rng(23122026)
    draws = np.vstack([np.ones(3), rng.multinomial(3, [1/3]*3, repeats)]).astype('i2')
    w = np.ones((3, repeats + 1, n), dtype='i2')
    for task, classes in enumerate((2, 4, 4)):
        size = n // classes
        for c in range(classes):
            w[task, 1:, c::classes] = rng.multinomial(size, np.full(size, 1/size), repeats)
    return draws, w


def means(a, weights, eligible=None):
    # Each cell is one draw of one task at one layer (or one stage or one readout).
    draws, w = weights
    if a.ndim == 3:
        a = a[:, :, None, :]
    if eligible is None:
        eligible = np.ones_like(a, dtype=bool)
    elif eligible.ndim == 3:
        eligible = eligible[:, :, None, :]
    out = np.zeros(len(draws))
    for t in range(3):
        def total(x):
            return np.einsum('bn,dln->bdl', w[t], x.astype(float), optimize=True)
        den = total(eligible[t])
        assert den.min() > 0
        cells = total(a[t] * eligible[t]) / den
        out += (cells.mean(-1) * draws).sum(1) / 9
    return out


def compare(metric, method, x, ref, y, level=97.5):
    q = (100 - level) / 200

    def bounds(a):
        low, high = np.quantile(a[1:], [q, 1 - q])
        return a[0], low, high

    assert np.isfinite(x).all() and np.isfinite(y).all()
    return dict(zip(('metric', 'method', 'reference', 'level', 'mean', 'lo', 'hi',
                     'ref_mean', 'ref_lo', 'ref_hi', 'diff', 'diff_lo', 'diff_hi'),
                    (metric, method, ref, level, *bounds(x), *bounds(y), *bounds(x-y))))


def contrasts(metric, scores, target):
    for k, values in scores.items():
        if k != target:
            yield compare(metric, target, scores[target], k, values)


def ranking(panel, weights, prefix='diag_', subset=None):
    """Within-cell AUROC with optional weighting by the number of available pairs."""
    draws, w = weights
    if prefix == 'diag_':
        good, end = panel['init_probe'], panel['G_probe']
    else:
        good, end = panel['good'], panel['p_raw']
    scores = {k[len(prefix):]: v for k, v in panel.items() if k.startswith(prefix)}
    if subset is not None:
        good = good & panel[subset][:, :, None, :]
        scores = {k: scores[k] for k in (HALF, 'centroid_shift', 'negative_margin',
                                         'centered_shift', 'batch_combo', 'perm_half')}
        for k in ('js', 'uncertainty', 'choice_drop', 'logit_shift', 'output_combo'):
            scores[k] = np.broadcast_to(panel[k][:, :, None, :], good.shape)
    totals = {k: np.zeros(len(draws)) for k in scores}
    pair_count = np.zeros(len(draws))
    for t, d, layer in np.ndindex(3, 3, 3):
        ok = good[t, d, layer]
        lost, kept = ok & ~end[t, d, layer], ok & end[t, d, layer]
        a = np.ascontiguousarray(w[t][:, lost], dtype=float)
        b = np.ascontiguousarray(w[t][:, kept], dtype=float)
        pairs = a.sum(1) * b.sum(1)
        if subset is None:
            assert np.all((pairs > 0) | (draws[:, d] == 0))
            factor = draws[:, d] / (27 * np.maximum(1, pairs))
        else:
            pair_count += draws[:, d] * pairs
            factor = draws[:, d]
        for k, values in scores.items():
            score = values[t, d, layer]
            x, y = score[lost, None], score[None, kept]
            wins = (x > y) + 0.5 * (x == y)
            totals[k] += factor * np.einsum('bi,bi->b', a @ wins, b)
    if subset is not None:
        assert np.all(pair_count > 0)
        totals = {k: x / pair_count for k, x in totals.items()}
    yield from contrasts((subset or prefix + 'equal') + '_auc', totals, HALF)


def checkpoints(panel, drift, weights):
    for key in ('probe', 'choice', 'full'):
        before = panel['init_' + key]
        for stage, mask in [('after', None), ('retention', before)]:
            f, g = [100 * means(panel[m + '_' + key], weights, mask) for m in 'FG']
            yield compare(stage + '_' + key, 'F', f, 'G', g)

    # The same acquired task occurs at two different stages in different orders.
    acq_weights = resample(128)
    for key in ('new_choice', 'new_full'):
        def acquired(a):
            return np.stack([np.stack([a[(t-j-1) % 3, :, j] for j in range(2)], 1)
                             for t in range(3)])
        f, g = [100 * means(acquired(panel[m + '_' + key]), acq_weights) for m in 'FG']
        yield compare(key, 'F', f, 'G', g, 90.)

    values = {}
    for m in 'FG':
        s, a = drift[m + '_' + HALF], drift[m + '_gram_motion']
        r = drift['initial_template'].astype(float)
        b = 2*s - a - r
        shift = drift['G_centroid_shift'].astype(float)
        if m == 'F':
            shift += drift['delta_centroid_shift']
        metrics = dict(half_perimeter=s, gram_motion=a, oriented_excess=s-r,
                       area=np.sqrt(np.maximum(0, s*(s-a)*(s-r)*(s-b))), centroid_shift=shift)
        values[m] = {k: means(v, weights) for k, v in metrics.items()}
    for k in values['F']:
        yield compare(k, 'F', values['F'][k], 'G', values['G'][k])


def repairs(panel, weights):
    patched = {k[2:]: v for k, v in panel.items() if k.startswith('p_')}
    # Exact mean over all size-51 random subsets of the 256 queries.
    p = 51/N
    patched['random'] = (1-p)*patched['raw'] + p*patched['all']
    buffers = {k[7:]: v.mean(3) for k, v in panel.items() if k.startswith('buffer_')}
    for metric, ok in [('accuracy', None), ('retention', panel['good'])]:
        scores = {k: 100 * means(v, weights, ok) for k, v in patched.items()}
        for target in (ORIENTED, HALF):
            yield from contrasts('p_' + metric, scores, target)
        for mode in ('3_', '4_', '3raw_'):
            vals = {k: 100 * means(v, weights, ok) for k, v in buffers.items() if k.startswith(mode)}
            vals['raw'] = scores['raw']
            yield from contrasts('buffer_' + metric, vals, mode + HALF)


def operating_point(ranks, fixed, ok, full, weights):
    """Threshold the latest expert against the better of the first two experts."""
    draws, w = weights
    results = {}
    for t, d in np.ndindex(3, 3):
        latest = (t + 2) % 3
        old, new = ranks[t, d]
        wo, wn = w[t], w[latest]
        # Find the 90% cut in each bootstrap sample. Tied copies share one score.
        ix = np.argsort(-new)
        ix = ix[ok[latest, d, ix]]
        counts = np.cumsum(wn[:, ix], axis=1, dtype=np.int32)
        eligible = counts[:, -1]
        keep = (9 * eligible) // 10
        assert keep.min() > 0
        cut = new[ix[(counts >= keep[:, None]).argmax(1)]]
        routed = (old >= 0) & (old < cut[:, None])
        good = wo * ok[t, d]
        unrestricted = wo * full[t, d]
        metrics = dict(fixed_new=(wn * (fixed[t, d, 1] & ok[latest, d])).sum(1)/N,
                       fixed_ret=(good * fixed[t, d, 0]).sum(1)/good.sum(1),
                       roc_new=keep/N, roc_share=keep/eligible,
                       roc_ret=(routed * good).sum(1)/good.sum(1),
                       roc_full_ret=(routed * unrestricted).sum(1)/unrestricted.sum(1),
                       roc_full_new=((new >= cut[:, None]) * full[latest, d] * wn).sum(1)/N)
        for k, a in metrics.items():
            results[k] = results.get(k, 0.) + 100 * draws[:, d] * a / 9
    return results


def routing(panel, weights):
    valid = np.broadcast_to(panel['length14'][:, None, :], (3, 3, N))
    ok, full = panel['init_choice'], panel['init_full']
    scores = {}
    for key, hit in panel.items():
        if not key.startswith('route_'):
            continue
        k = key[6:]
        vals = dict(routing=100*means(hit, weights),
                    routing_14_tokens=100*means(hit, weights, valid),
                    argmax_joint=100*means(hit & ok, weights),
                    argmax_full=100*means(hit & full, weights),
                    argmax_ret=100*means(hit, weights, ok))
        if 'joint_' + k in panel:
            vals.update(operating_point(panel['joint_' + k], panel['fixed_' + k], ok, full, weights))
        for metric, x in vals.items():
            scores.setdefault(metric, {})[k] = x
    for metric, vals in scores.items():
        yield from contrasts(metric, vals, 'product')
        for method in vals:
            if method not in ('rank', 'product'):
                yield compare(metric, method, vals[method], 'rank', vals['rank'])


def report(root):
    def read(name):
        with np.load(root / (name + '.npz'), allow_pickle=False) as f:
            return dict(f)
    p = read('panel')
    weights = resample()
    for key in ('diag_', 'sep_'):
        yield from ranking(p, weights, key)
    for subset in ('same_choice', 'same_token', 'both_correct'):
        yield from ranking(p, weights, subset=subset)
    yield from checkpoints(p, read('drift'), weights)
    yield from repairs(p, weights)
    yield from routing(p, weights)


def selected(row):
    metric, method, ref = row['metric'], row['method'], row['reference']
    if method == 'F':
        return metric != ORIENTED
    if metric in ('diag_equal_auc', 'sep_equal_auc', 'same_choice_auc'):
        return ref in ('centroid_shift', 'batch_combo', 'js')
    if metric in ('p_accuracy', 'p_retention'):
        return method == ORIENTED and ref in ('raw', 'random', HALF, 'confidence_drop')
    if metric == 'buffer_retention':
        return method == '3_half_perimeter' and ref == '3_uniform'
    return (metric in ('routing', 'routing_14_tokens', 'fixed_new', 'fixed_ret', 'roc_new', 'roc_ret')
            and method == 'product' and ref in ('rank', 'semiperim', 'pc1'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--csv', type=Path, help='Write every contrast, including secondary analyses')
    args = parser.parse_args()
    with np.load(args.data / 'panel.npz', allow_pickle=False) as data:
        ok, kept = data['init_probe'], data['G_probe']
        for label, mask in [('all', ok), ('same_choice', ok & data['same_choice'][:, :, None, :])]:
            lost = (mask & ~kept).sum(-1)
            pairs = (lost * (mask & kept).sum(-1)).sum()
            print(f'{label}: {mask.sum()} initially correct probe decisions, {lost.sum()} lost, {pairs} pairs')
    print('Metric                 Method             Reference              Mean         Ref       Delta   Paired interval')
    rows = []
    for row in report(args.data):
        rows.append(row)
        if selected(row):
            print(('{metric:<22} {method:<18} {reference:<18} {mean:11.6f} {ref_mean:11.6f} '
                   '{diff:+11.6f}  [{diff_lo:+.6f}, {diff_hi:+.6f}]').format(**row), flush=True)
    if args.csv:
        with args.csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
