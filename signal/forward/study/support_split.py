"""Sensitivity for archived G. Use one half of support for centroids and the other for fitting the independent probe, in both directions."""
from diagnostic import *

def run(root):
    for o in ('SNQ','NQS','QSN'):
        for d in range(3):
            with np.load(root/f'evaldata/d{d}_{o[0]}.npz') as data: x=dict(data)
            with np.load(root/f'results/d{d}_{o}_G.npz') as out:
                for l in (8,16,23):
                    fit,ty,x0,x1,y=x[f'fit{l}'],x['ty'],x[f'test{l}'],out[f'h{l}'],x['y']
                    for i in (0,1):
                        idx=np.arange(len(ty))//64==i
                        sc=scores(fit[idx],ty[idx],x0,x1)
                        ok,lost=probe(fit[~idx],ty[~idx],x0,x1,y)
                        yield dict(order=o,draw=d,layer=l,anchor_half=i,eligible=ok.sum(),forgotten=lost[ok].sum(),
                                   **{n:auc(s[ok],lost[ok]) for n,s in sc.items()})
if __name__=='__main__':
    rows=list(run(Path(sys.argv[1])))
    with open('support_split.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for k in list(rows[0])[6:]: print(k,np.mean([r[k] for r in rows]))
