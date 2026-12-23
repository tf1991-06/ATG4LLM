"""Additional v1.3 checkpoint comparison, not a new training run.

Run from the lab directory. --extract consumes the verified cache plus the
archived v1.3 tensors. Without flags only shared.py, NumPy and results/fg.npz
are needed. Difference always means F minus G. Intervals are descriptive.
"""
from shared import np, Path, R, save, resample, means, stats
import argparse
import hashlib

ORDERS = ('SNQ', 'NQS', 'QSN')
LAYER = (8, 16, 23)
NC = {'S': 2, 'N': 4, 'Q': 4}
CODES = np.array([357, 417, 351, 414])
READOUTS = ('probe', 'choice', 'full')
GEO = ('half_perimeter', 'gram_motion', 'oriented_excess', 'area', 'centroid_shift')
ROOT = Path(__file__).resolve().parent
# v1.3 sequential/analysis/scores.csv, commit 8e1fd96. Concatenate the bytes
# represented by bits_hex for each (method, metric, order, draw) below.
GOLD = 'bfe1a69c84a230eba99075a01e39ec8886594dd20734896e64bed13238235711'


def check_archive(z):
    packed = []
    for method in 'FG':
        for mode in ('full', 'choice'):
            b = z[method+'_new_'+mode]
            assert b.shape == (3, 3, 2, 128) and b.dtype == np.bool_
            packed.append(np.packbits(b, bitorder='big').tobytes())
    if hashlib.sha256(b''.join(packed)).hexdigest() != GOLD:
        raise ValueError('Immediate acquisition disagrees with v1.3 item scores')


def decisions(token, logit, task, n):
    assert token.shape == (n,) and logit.shape == (n, 4)
    assert np.all((token >= 0) & (token < 248320)) and np.isfinite(logit).all()
    k = NC[task]
    y = np.arange(n) % k
    return {'full': token == CODES[y], 'choice': logit[:, :k].argmax(1) == y}


def extract(root, cache=Path('cache'), n=256):
    from diagnostic import scores, probe
    data = []
    for o in ORDERS:
        t = o[0]
        y = np.arange(n) % NC[t]
        for d in range(3):
            prefix = f'verify_{d}_{t}_'
            with np.load(root/f'evaldata/d{d}_{t}.npz') as a:
                ty = a['ty']
                assert np.array_equal(ty, np.arange(128) % NC[t])
                fit = [a[f'fit{l}'] for l in LAYER]
            with np.load(cache/(prefix+'init.npz')) as init:
                first = [init[f'h{l}'] for l in LAYER]
                entry = {'init_'+k: v for k,v in decisions(init['token'],init['logit'],t,n).items()}
            for method in 'FG':
                with np.load(root/f'results/d{d}_{o}_{method}.npz') as old:
                    tok, lg = old['new_token'], old['new_logit']
                    assert tok.shape == (2,128) and lg.shape == (2,128,4)
                    acq = [decisions(tok[j], lg[j], cur, 128) for j, cur in enumerate(o[1:])]
                    for mode in ('full','choice'):
                        entry[method+'_new_'+mode] = np.stack([a[mode] for a in acq])
                with np.load(cache/(prefix+method+'.npz')) as last:
                    for k,v in decisions(last['token'],last['logit'],t,n).items():
                        entry[method+'_'+k] = v
                    layers = []
                    for i,l in enumerate(LAYER):
                        after = last[f'h{l}']
                        assert fit[i].shape == (128,1024)
                        assert first[i].shape == after.shape == (n,1024)
                        assert all(np.isfinite(q).all() for q in (fit[i],first[i],after))
                        args = fit[i],ty,first[i],after
                        ok, lost = probe(*args,y)
                        s = scores(*args)
                        # Excess over the no-motion triangle, where B=A.
                        s['oriented_excess'] = s['half_perimeter'] - s['initial_template']
                        layers.append(dict(initial=ok,probe=~lost,**{key:s[key] for key in GEO}))
                    init_ok = np.stack([a['initial'] for a in layers])
                    assert np.array_equal(init_ok,entry.setdefault('init_probe',init_ok))
                    for key in ('probe', *GEO):
                        entry[method+'_'+key] = np.stack([a[key] for a in layers])
            data.append(entry)
    # [first task/order, training draw, optional layer or stage, item]
    z = {k:np.stack([a[k] for a in data]).reshape((3,3)+data[0][k].shape) for k in data[0]}
    check_archive(z)
    np.savez_compressed(R/'fg.npz',**z)


def paired(name, unit, f, g, level=97.5):
    def interval(x):
        if level == 97.5:
            return stats(x)
        return x[0], *np.quantile(x[1:], [.05,.95])
    a,lo,hi = interval(f)
    b,low,high = interval(g)
    delta,l,h = interval(f-g)
    return dict(metric=name,unit=unit,F=a,G=b,diff=delta,diff_lo=l,diff_hi=h,
                level=level,F_lo=lo,F_hi=hi,G_lo=low,G_hi=high)


def acquisition(z):
    check_archive(z)
    blk,w = resample(128)
    rows = []
    for mode in ('full','choice'):
        f,g = [z[m+'_new_'+mode] for m in 'FG']
        def mean(a):
            # Shared items and bootstrap weights when a task occurs at
            # different stages. Use the acquired task, not the first task.
            per_task = np.stack([np.stack([a[(t-j-1)%3,:,j] for j in range(2)],1)
                                 for t in range(3)])
            return means(per_task,blk,w)
        r=paired('new_'+mode,'percent',mean(f),mean(g),90.)
        rows.append(dict(**r,mismatches=int((f!=g).sum()),n=f.size,
                         equivalent=int(r['diff_lo'] > -1 and r['diff_hi'] < 1)))
    save('fg_acquisition.csv',rows)


def groups(name,unit,f,g):
    # Input contains one estimate per task × draw × layer (or readout).
    def record(group,key,x,y):
        return dict(metric=name,unit=unit,group=group,key=key,cells=x.size,
                    F=x.mean(),G=y.mean(),diff=(x-y).mean())
    for t,o in enumerate(ORDERS):
        yield record('task',o[0],f[t],g[t])
    for d in range(3):
        yield record('draw',d,f[:,d],g[:,d])
    if f.ndim==3:
        for j,l in enumerate(LAYER):
            yield record('layer',l,f[:,:,j],g[:,:,j])
            for t,o in enumerate(ORDERS):
                yield record('task_layer',o[0]+'_'+str(l),f[t,:,j],g[t,:,j])


def summarize(z, n=256):
    acquisition(z)
    blk,w=resample(n)
    rows=[]; detail=[]; counts=[]
    def add(name,x,y,eligible=None,scale=100):
        unit='percent' if scale==100 else 'native'
        def estimate(a):
            per=a.mean(-1) if eligible is None else (a*eligible).sum(-1)/eligible.sum(-1)
            r=means(a,blk,w,eligible)*(scale/100.)
            assert np.isclose(r[0],scale*per.mean())
            return r,scale*per
        f,a=estimate(x);g,b=estimate(y)
        rows.append(paired(name,unit,f,g))
        detail.extend(groups(name,unit,a,b))
    for key in READOUTS:
        before,f,g=(z[m+'_'+key] for m in ('init','F','G'))
        shape=(3,3,3,n) if key=='probe' else (3,3,n)
        assert all(a.dtype==np.bool_ and a.shape==shape for a in (before,f,g))
        add('before_'+key,before,before)
        add('after_'+key,f,g)
        add('retention_'+key,f,g,before)
        for which,mask in [('all',np.ones_like(before)),('initial_correct',before)]:
            counts.append(dict(readout=key,subset=which,n=int(mask.sum()),
                  both=int((mask&f&g).sum()),F_only=int((mask&f&~g).sum()),
                  G_only=int((mask&g&~f).sum()),neither=int((mask&~f&~g).sum())))
    for key in GEO:
        f,g=(z[m+'_'+key] for m in 'FG')
        assert all(a.shape==(3,3,3,n) and np.isfinite(a).all() for a in (f,g))
        add(key,f,g,scale=1)
    save('fg_summary.csv',rows)
    save('fg_groups.csv',detail)
    save('fg_counts.csv',counts)
    for r in rows:
        print('{metric:22s} F={F:.6f} G={G:.6f} F-G={diff:+.6f} [{diff_lo:+.6f},{diff_hi:+.6f}]'.format(**r))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',action='store_true',help='First build the compact paired archive')
    parser.add_argument('--archive',type=Path,default=(ROOT/'evaldata').resolve().parent,
                        help='Path containing v1.3 evaldata/ and results/ for --extract')
    args=parser.parse_args()
    R.mkdir(exist_ok=True)
    if args.extract:
        extract(args.archive)
    with np.load(R/'fg.npz',allow_pickle=False) as a:
        summarize(dict(a))
