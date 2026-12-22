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
    # An empty initial-correct set on an auxiliary model-output endpoint can
    # occur even when the independent classifier retained eligible cases.
    # Leave that auxiliary conditional rate undefined and retain the primary.
    check = [j for j,f in enumerate(FIELDS) if f not in ('ret_full','ret_choice')]
    if not np.isfinite(out[0,:,check]).all():
        raise ValueError(f'No initially correct items in an observed stratum of {order}')
    return out


def discordance(paths):
    """Counts are repeated observations across runs/layers, not independent items."""
    entries = []
    for m,r in PAIRS:
        i,j = METHODS.index(m),METHODS.index(r)
        for metric, initial, final in (('ret','before','after'), ('ret_full','full0','full1'),
                                        ('ret_choice','choice0','choice1')):
            a = np.concatenate([x[final][i][x[initial][i]] for x in paths])
            b = np.concatenate([x[final][j][x[initial][j]] for x in paths])
            entries.append(dict(method=m, ref=r, metric=metric, eligible=len(a),
                                kept_both=int((a & b).sum()), only_method=int((a & ~b).sum()),
                                only_ref=int((b & ~a).sum()), lost_both=int((~a & ~b).sum())))
    return entries


def main(scores=HERE/'scores', dest=HERE/'analysis', reps=10000, seed=SEED):
    """Compute all pairwise contrasts. Bonferroni correction applies to ret only."""
    if reps < 1:
        raise ValueError('at least one replicate is required')
    rng = np.random.default_rng(seed)
    blocks = np.vstack([np.ones((1,3)),rng.multinomial(3, np.full(3,1/3), reps)])
    labels = {t:np.arange(128)%k for t,k in NCLASS.items()}
    new_w = {t:weights(y, reps, rng) for t,y in labels.items()}
    # Count correct acquisitions, shared per task across the two orders in which it is new.
    counts = {mode:{t:np.zeros((3,len(METHODS),128),dtype=np.int64) for t in labels}
              for mode in NEW}
    totals = np.zeros((reps+1,len(METHODS),len(FIELDS)))
    observed = np.zeros((3,3,len(METHODS),len(FIELDS)))
    paths = []
    for oi, o in enumerate(ORDERS):
        old_w = weights(np.arange(192)%NCLASS[o[0]], reps, rng)
        for d in range(3):
            x = load_path(scores,d,o)
            paths.append(x)
            val = path_estimates(x,o,old_w,new_w)
            observed[oi,d] = val[0]
            w = blocks[:,d,None,None]
            # A block not drawn cannot invalidate that replicate.
            totals += np.multiply(val,w,out=np.zeros_like(val),where=w>0)
            for mode in NEW:
                for j,t in enumerate(o[1:]):
                    counts[mode][t][d] += x[mode][:,j]
    totals /= 9
    if not np.allclose(totals[0], observed.mean(axis=(0,1)), atol=1e-12, rtol=0, equal_nan=True):
        raise ArithmeticError('path weights disagree with point estimates')
    tabs = {k:[] for k in ('summary','by_order','by_draw','by_route','acquisition','contrasts')}
    tabs['discordant'] = discordance(paths)
    for mi,m in enumerate(METHODS):
        def summarize(tab, values, **keys):
            tabs[tab].append(dict(method=m, **keys, **dict(zip(FIELDS,values))))
        summarize('summary', totals[0,mi])
        for d in range(3):
            summarize('by_draw',observed[:,d,mi].mean(axis=0),draw=d)
        for oi,o in enumerate(ORDERS):
            summarize('by_order',observed[oi,:,mi].mean(axis=0),order=o)
            for d in range(3):
                summarize('by_route',observed[oi,d,mi],draw=d,order=o)

    n_units = 3*3*2*128
    for m,r in PAIRS:
        i,j = METHODS.index(m),METHODS.index(r)
        for mode in NEW:
            idx = FIELDS.index(mode)
            scores_mc = totals[:,i,idx]-totals[:,j,idx]
            lo,hi = limits(scores_mc[1:],.90)
            delta = {t:x[:,i]-x[:,j] for t,x in counts[mode].items()}
            pmf = exact(delta, labels, n_units)
            ends = np.searchsorted(np.cumsum(pmf)+1.e-12, [.05,.95])
            l,h = 100*(ends-n_units)/n_units
            if abs(sum(a.sum() for a in delta.values())*100/n_units-scores_mc[0])>1e-9:
                raise ArithmeticError('incorrect acquisition point estimate')
            tabs['acquisition'].append(dict(method=m,ref=r,metric=mode,level=totals[0,i,idx],
                baseline=totals[0,j,idx],diff=scores_mc[0],lo90=lo,hi90=hi,exact_lo90=l,
                exact_hi90=h,equiv=int(min(l,lo)>=-1-1e-12 and max(h,hi)<=1+1e-12)))
    matched = int(all(row['equiv'] for row in tabs['acquisition']))
    for m,r in PAIRS:
        i,j = METHODS.index(m),METHODS.index(r)
        for k,f in enumerate(FIELDS):
            gap = totals[:,i,k]-totals[:,j,k]
            lo,hi = limits(gap[1:],.95)
            al,ah = limits(gap[1:],1-.05/len(PAIRS))
            # Sensitivity across all four planned model sizes, regardless
            # of the number of sizes that have been fully scored so far.
            gl,gh = limits(gap[1:],1-.05/(4*len(PAIRS)))
            n_valid = int(np.isfinite(gap[1:]).sum())
            # Positive drop = greater forgetting; reverse only for the win counts.
            pa = (observed[:,:,i,k]-observed[:,:,j,k])*(-1 if f=='drop' else 1)
            valid = bool(matched and f=='ret' and n_valid==reps)
            tabs['contrasts'].append(dict(method=m,ref=r,metric=f,level=totals[0,i,k],
                baseline=totals[0,j,k],diff=gap[0],lo95=lo,hi95=hi,lo_adj=al,hi_adj=ah,
                n_valid=n_valid,wins=int((pa>1e-10).sum()),ties=int((abs(pa)<=1e-10).sum()),
                losses=int((pa<-1e-10).sum()),matched=matched,
                improved=int(valid and al>1e-10),worse=int(valid and ah< -1e-10),
                lo40=gl,hi40=gh,improved40=int(valid and gl>1e-10),
                worse40=int(valid and gh< -1e-10)))
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    for k,rows in tabs.items():
        save(dest/(k+'.csv'),rows)
    (dest/'comparison.txt').write_text(
        f'Seed {seed}, paired replicates {reps}, acquisition checks passed '
        f'{sum(x["equiv"] for x in tabs["acquisition"])}/20.\n'
        'Equal-weight first-task conditional retention, per layer and route.\n'
        'Drop = before minus after. Other rates are higher if favorable.\n'
        'Signs are method minus reference in percentage points.\n'
        'Adjusted limits are 99.5%, confirmatory only for the ten ret contrasts.\n'
        'lo40 and hi40 are 99.875% sensitivity limits over four planned model sizes.\n'
        'Each acquisition check requires both simulated and exact 90% intervals within ±1 pt.\n'
        'Zero eligible observations invalidate a replicate when the affected path was drawn.\n'
        'The 3 orders were held fixed. Only 3 independently resampled training draws.\n',
        encoding='utf-8')
    return tabs


def self_test():
    """Deterministic fixtures under a temporary directory, no real model required."""
    from tempfile import TemporaryDirectory
    # Exhaustive comparison with the finite bootstrap PMF for two draws and two items.
    delta = np.array([[1,-1],[1,0]])
    prob = exact({'S':delta},{'S':np.array([0,0])},4)
    expected = np.zeros(9)
    for a,b,u,v in itertools.product(range(2),repeat=4):
        expected[4+delta[a,u]+delta[b,u]+delta[a,v]+delta[b,v]] += 1/16
    np.testing.assert_allclose(prob,expected,atol=1e-12)
    assert exact({'Q':np.zeros((3,4),int)},{'Q':np.arange(4)},12)[12] > .999999
    sample = weights(np.array([0,1,1,0]),50,np.random.default_rng(1))
    assert np.all(sample[:,[0,3]].sum(axis=1)==2)
    assert np.all(sample[:,[1,2]].sum(axis=1)==2)
    with TemporaryDirectory() as folder:
        base = Path(folder)
        for d,o,m in itertools.product(range(3),ORDERS,METHODS):
            z = {k:np.ones(shape,bool) for k,shape in SHAPES.items()}
            z['before'][0,96:] = False
            z['after'][0,96:] = False
            if m in 'BC':
                z['after'][0,:48] = False
                z['after'][1,:48] = False
            if m=='D':
                z['after'][2,:64*d] = False
            np.savez(base/f'd{d}_{o}_{m}.npz',**z)
        t = main(base,base/'stats',reps=200)
        assert len(t['by_route'])==45 and len(t['acquisition'])==20
        assert len(t['contrasts'])==len(PAIRS)*len(FIELDS)
        assert all(z['equiv'] for z in t['acquisition'])
        assert all(z['diff']==z['lo90']==z['hi90']==z['exact_lo90']==z['exact_hi90']==0 for z in t['acquisition'])
        assert abs(t['summary'][1]['ret']-75)<1e-10
        assert abs(t['summary'][3]['ret']-100*8/9)<1e-10
        def contrast(rows,m,r):
            return next(z for z in rows['contrasts'] if z['method']==m and z['ref']==r and z['metric']=='ret')
        row = contrast(t,'C','B')
        assert row['lo_adj']==row['hi_adj']==0 and row['ties']==9
        assert contrast(t,'E','B')['improved'] and contrast(t,'B','A')['worse']
        # Deliberately break acquisition matching. No retention conclusion should remain.
        p = base/'d0_SNQ_E.npz'
        with np.load(p) as src:
            changed = dict(src)
        changed['new_choice'][:]=False
        np.savez(p,**changed)
        t = main(base,base/'stats2',reps=200)
        assert not contrast(t,'E','B')['matched'] and not contrast(t,'E','B')['improved']
        assert all(r['lo_adj']<=r['hi_adj'] for r in t['contrasts'])
        # A differing initial snapshot is a malformed pairing, never silently accepted.
        changed['full0'][0]=False
        np.savez(p,**changed)
        try:
            load_path(base,0,'SNQ')
        except ValueError as e:
            assert 'initial correctness differs' in str(e)
        else:
            raise AssertionError('failed to detect mismatched baseline')
        # Rare zero denominators must be marked, not filled with zeros.
        x = load_path(base,1,'SNQ')
        x['before'][:,:,1:]=False
        w = np.ones((2,192));w[1,0]=0
        values = path_estimates(x,'SNQ',w,{k:np.ones((2,128)) for k in NCLASS})
        assert np.isnan(values[1,:,FIELDS.index('ret')]).all()
        assert np.isfinite(values[1,:,FIELDS.index('ret_full')]).all()
    print('PASS exact PMF, stratification, paired paths, conditional denominators, '
          'multiplicity and acquisition gating, baseline validation.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores',type=Path,default=HERE/'scores')
    parser.add_argument('--dest',type=Path,default=HERE/'analysis')
    parser.add_argument('--reps',type=int,default=10000)
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--self-test',action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        result = main(args.scores,args.dest,args.reps,args.seed)
        print((args.dest/'comparison.txt').read_text())
        for r in result['summary']:
            print(r['method'],*(f'{k} {r[k]:.5f}' for k in (*NEW,'before','after','ret')))
