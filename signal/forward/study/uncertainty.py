"""Paired, stratified bootstrap for diagnostic.py. No classifier is refitted."""
from diagnostic import scores,probe,auc,np,Path
import sys,csv

def archive(root,method='G'):
    for o in ('SNQ','NQS','QSN'):
        for d in range(3):
            with np.load(root/f'evaldata/d{d}_{o[0]}.npz') as data: x=dict(data)
            with np.load(root/f'results/d{d}_{o}_{method}.npz') as out:
                for l in (8,16,23):
                    args=x[f'fit{l}'],x['ty'],x[f'test{l}'],out[f'h{l}']
                    ok,lost=probe(*args,x['y'])
                    yield o,d,l,x['y'],ok,lost,scores(*args)

def curve(s,lost,w):
    # For each ordered score group, count retained items with lower scores
    # and half of ties. Excludes non-eligible items via prior slicing.
    ids=np.argsort(s)
    y=lost[ids]
    idx=np.flatnonzero(np.r_[True,np.diff(s[ids])!=0])
    weights=w[:,ids].astype(np.float64)
    f=np.add.reduceat(weights*y,idx,axis=1)
    r=np.add.reduceat(weights*(~y),idx,axis=1)
    with np.errstate(invalid='ignore'):
        return (f*(r.cumsum(1)-.5*r)).sum(1)/(f.sum(1)*r.sum(1))

def boot(cells,reps=10000,seed=231226,k=10,
         names=('half_perimeter','centroid_shift','simple_cosine_triangle','gram_motion',
                'negative_margin','rms_l2','centered_shift','final_template','template_average','area','batch_combo')):
    """cells = iterable (order, draw, layer, class labels, ok, lost, scores dict).
    k is the family size for the optional multiplicity correction.
    """
    cells=list(cells)
    rng=np.random.default_rng(seed)
    draws=sorted(set(d for o,d,*_ in cells))
    n=len(draws)
    blocks=np.vstack([np.ones(n),rng.multinomial(n,[1/n]*n,reps)])
    totals={key:np.zeros(reps+1) for key in names}
    items={}
    for o,d,l,y,ok,lost,s in cells:
        if o not in items:
            W=np.ones((reps+1,len(y)),dtype=np.int16)
            for c in np.unique(y):
                ids=np.flatnonzero(y==c);m=len(ids)
                W[1:,ids]=rng.multinomial(m,[1/m]*m,reps)
            items[o]=W,y
        W,y0=items[o]
        assert np.array_equal(y,y0)
        wt=blocks[:,draws.index(d)]
        ws=W[:,ok]
        for key in names:
            a=curve(s[key][ok],lost[ok],ws)
            assert abs(a[0]-auc(s[key][ok],lost[ok]))<1.e-12
            totals[key]+=np.where(wt==0,0,wt*a)/len(cells)
    ref=totals[names[0]]
    rows=[]
    for key,a in totals.items():
        delta=ref-a
        keep=np.isfinite(delta[1:])
        lo,hi=np.quantile(a[1:][keep],[.025,.975])
        v=delta[1:][keep]
        L,H,A,B=np.quantile(v,[.025,.975,.025/k,1-.025/k])
        rows.append(dict(score=key,auc=a[0],lo95=lo,hi95=hi,gap=delta[0],
                         gap_lo95=L,gap_hi95=H,gap_lo_adj=A,gap_hi_adj=B,
                         valid=keep.sum()))
    return rows

if __name__=='__main__':
    rows=boot(archive(Path(sys.argv[1])))
    with open('archival_G_bootstrap.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:print(r['score'],np.round(list(r.values())[1:-1],4),r['valid'])
