"""Optional conversion from a complete forward run to the compact numerical release."""
import argparse
from pathlib import Path

import numpy as np


def ordinal(a):
    """Dense within-cell order. A tie in the score remains a tie in the archive."""
    assert a.shape[-1] == 256 and np.isfinite(a).all()
    return np.apply_along_axis(lambda x: np.unique(x, return_inverse=True)[1], -1, a).astype('u1')


def joint(scores, thresholds):
    # Reproduce the fixed tiny tie break before reducing scores to order statistics.
    tie = np.random.default_rng(2266).uniform(-1e-10, 1e-10, (3, 3, 256))
    ranks = np.empty((3, 3, 2, 256), dtype=np.int16)
    fixed = np.empty_like(ranks, dtype=bool)
    for t in range(3):
        mid, latest = (t + 1) % 3, (t + 2) % 3
        for d, a in enumerate(scores):
            margin = a[:, :, latest] - np.maximum(a[:, :, t], a[:, :, mid]) + tie[d]
            old, new = margin[t], margin[latest]
            x, y = a[t, :, t], a[t, :, mid]
            choose = (x > y) | ((x == y) & (t < mid))
            theta = thresholds[d, latest]
            fixed[t, d] = [choose & (old < theta), new >= theta]
            # Keep the common order of the old/latest margins. Mark impossible old routes.
            _, index = np.unique(np.r_[old, new], return_inverse=True)
            ranks[t, d] = index.reshape(2, 256)
            ranks[t, d, 0, ~choose] = -1
    return ranks, fixed


def pack(root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    def load(name):
        with np.load(root / 'results' / (name + '.npz'), allow_pickle=False) as f:
            return dict(f)

    audit, fg = load('audit'), load('fg')
    panel = {k: v for k, v in fg.items() if v.dtype == bool}
    for k, v in audit.items():
        if k.startswith(('diag_', 'sep_')):
            panel[k] = ordinal(v).reshape(3, 3, 3, 256)
        elif (k.startswith('p_') and k != 'p_random') or k == 'good':
            panel[k] = v.reshape(3, 3, 3, 256)
    for k, v in load('output').items():
        if k != 'all':
            panel[k] = (v if v.dtype == bool else ordinal(v)).reshape(3, 3, 256)
    for k, v in load('buffers').items():
        panel['buffer_' + k] = v
    with np.load(root / 'cache' / 'verify.npz', allow_pickle=False) as f:
        panel['length14'] = f['length'].reshape(3, 256) == 14

    for k, v in [('init_probe', audit['ok']), ('G_probe', ~audit['lost']),
                 ('init_choice', audit['init_choice']), ('G_choice', audit['end_choice']),
                 ('init_full', audit['init_full']), ('G_full', audit['end_full'])]:
        np.testing.assert_array_equal(panel[k], v.reshape(panel[k].shape))
    routes = load('routes')
    for k, v in routes.items():
        if k.endswith('_thr'):
            continue
        panel['route_' + k] = (v.argmax(-1) == np.arange(3)[None, :, None]).transpose(1, 0, 2)
        if k in ('product', 'rank', 'semiperim', 'norm', 'pc1', 'random1', 'stats', 'pc_end'):
            panel['joint_' + k], panel['fixed_' + k] = joint(v, routes[k + '_thr'])

    # Keep both main distances in binary64. The anchor distance is common to F and G.
    drift = {k: fg[k] for k in ('F_half_perimeter', 'G_half_perimeter', 'F_gram_motion', 'G_gram_motion')}
    drift['initial_template'] = audit['diag_initial_template'].reshape(3, 3, 3, 256).astype('f4')
    drift['G_centroid_shift'] = fg['G_centroid_shift'].astype('f4')
    drift['delta_centroid_shift'] = (fg['F_centroid_shift'] - fg['G_centroid_shift']).astype('f4')
    for name, data in [('panel', panel), ('drift', drift)]:
        np.savez_compressed(dest / (name + '.npz'), **data)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='Complete forward run directory')
    p.add_argument('dest', type=Path, help='New directory for the compact arrays')
    args = p.parse_args()
    pack(args.root, args.dest)
