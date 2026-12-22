"""Exploratory score-margin stability on the held-out 192 examples, no labels used for fitting."""
import compare as cp
import numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
def margin(scores,k):
    s=scores[:,:k].astype('d')
    t=np.arange(len(s))%k
    truth=s[np.arange(len(s)),t].copy()
    s[np.arange(len(s)),t]=-np.inf
    return truth-s.max(1)
def logits(h,U):
    x=h.astype('d')
    return x/np.sqrt((x*x).mean(1,keepdims=True)+1.e-6)@U.T
def report():
    rows=[];bias=[];cm=[]
    U=np.load(P/'base'/'axes.npz')['U']
    dest=P/'semantic_stats';dest.mkdir(exist_ok=True)
    for d in range(3):
        for order in cp.ORDERS:
            t=order[0];k=cp.NCLASS[t]
            with np.load(P/'evaldata'/f'd{d}_{t}.npz') as ref:
                initial={l:margin(logits(ref['test'+str(l)],U),k) for l in cp.LAYERS}
                initial[24]=margin(ref['logit'],k)
            for m in 'ABCDEFG':
                with np.load(P/'results'/f'd{d}_{order}_{m}.npz') as z:
                    after={l:margin(logits(z['h'+str(l)],U),k) for l in cp.LAYERS}
                    after[24]=margin(z['logit'],k)
                    first=initial[24]>0
                    pred=z['logit'][:,:k].argmax(1)[first]
                    gold=(np.arange(192)%k)[first]
                    counts=np.bincount(pred,minlength=4)
                    mat=np.zeros((k,k),int)
                    np.add.at(mat,(gold,pred),1)
                    assert mat.sum()==len(pred)
                    bias.append(dict(method=m,order=order,draw=d,n=len(pred),correct=mat.trace(),
                                A=counts[0],B=counts[1],C=counts[2],D=counts[3],
                                mode='ABCD'[counts.argmax()],mode_pct=100*counts.max()/len(pred)))
                    for ix,tx in enumerate(mat):
                        cm.append(dict(method=m,order=order,draw=d,label="ABCD"[ix],n=tx.sum(),
                               **{k_:w for k_,w in zip("ABCD",list(tx)+[0,0])}))
                    assert np.array_equal(after[24]>0,z['logit'][:,:k].argmax(1)==np.arange(192)%k)
                for l,x in initial.items():
                    y=after[l]
                    rows.append(dict(method=m,draw=d,order=order,layer=l,mae=float(abs(x-y).mean()),
                        mean_signed_change=float((y-x).mean()),positive_to_nonpositive=int(((x>0)&(y<=0)).sum()),
                        nonpositive_to_positive=int(((x<=0)&(y>0)).sum()),initial_positive=int((x>0).sum()),
                        final_positive=int((y>0).sum()),flip_pct=float(100*((x>0)!=(y>0)).mean())))
    cp.save(dest/'gap_stability.csv',rows)
    cp.save(dest/'answer_mix.csv',bias)
    cp.save(dest/'confusion.csv',cm)
    summary=[]
    for m in 'ABCDEFG':
        for l in (8,16,23,24):
            a=[r for r in rows if r['method']==m and r['layer']==l]
            summary.append(dict(method=m,layer=l,**{key:np.mean([r[key] for r in a]) for key in ('mae','mean_signed_change','flip_pct')}))
    cp.save(dest/'gap_summary.csv',summary)
if __name__=='__main__':report()
