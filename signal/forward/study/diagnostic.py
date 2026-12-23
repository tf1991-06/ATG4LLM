"""Offline ATG-inspired audit of formerly correct frozen-probe decisions.

Usage: python diagnostic.py <directory containing evaldata/ and results/>.
Requires NumPy. Retrospective, uses class labels of the original fit support.
The held-out query label and frozen probe never enter the risk scores.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import csv,sys
import numpy as np

def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def rms(x):
    x=np.asarray(x,dtype=np.float64)
    return x/np.sqrt(np.square(x).mean(-1,keepdims=True)+1e-6)

def gram(x):
    x=x-x.mean(-2,keepdims=True)
    return unit((x@x.swapaxes(-2,-1)).reshape(len(x),-1))

def dist(x,y):
    return np.linalg.norm(x-y,axis=-1)

def scores(fit,ty,before,after):
    """Input raw rows of fit support and paired old/final test features, plus support labels."""
    x,h,b=map(rms,(fit,before,after))
    k=int(ty.max()+1)
    z=x.mean(0)
    C=unit(np.stack([x[ty==i].mean(0) for i in range(k)])-z)
    u,v=unit(h-z),unit(b-z)
    bank=np.broadcast_to(C,(len(h),*C.shape))
    A=gram(np.concatenate([bank,u[:,None]],1))
    B=gram(np.concatenate([bank,v[:,None]],1))
    eye=np.eye(k)
    T=gram(np.concatenate([np.broadcast_to(eye,(k,k,k)),eye[:,None]],1))
    P=dist(A[:,None],T[None])
    c=P.argmin(1)
    D=T[c]
    a,r,t=dist(A,B),dist(A,D),dist(B,D)
    s=(a+r+t)*0.5
    q0,q1=u@C.T,v@C.T
    label=q0.argmax(1)
    rival=np.where(np.arange(k)==label[:,None],-np.inf,q1).max(1)
    y=q1[np.arange(len(q1)),label]
    # Explicit transductive control. Uses unlabeled batch moments, without filtering on correctness.
    standard=lambda r:(r-r.mean())/max(r.std(),1e-12)
    return dict(batch_combo=standard(rival-y)+standard(dist(q0,q1)),half_perimeter=s,area=np.sqrt(np.maximum(s*(s-a)*(s-r)*(s-t),0)),
                gram_motion=a,initial_template=r,final_template=t,
                template_average=(r+t)*0.5,rms_l2=dist(h,b),centered_shift=dist(u,v),
                centroid_shift=dist(q0,q1),negative_margin=rival-y,
                simple_cosine_triangle=(dist(u,v)+dist(u,C[label])+dist(v,C[label]))/2)

def probe(fit,ty,before,after,y):
    # Same ridge and input centering as the v1.3 held-out probe.
    x,h,b=map(rms,(fit,before,after))
    mu=x.mean(0);z=x-mu
    k=int(ty.max()+1)
    M=z@z.T
    M.flat[::len(x)+1]+=.1*np.trace(M)/len(x)
    W=np.linalg.solve(M,np.eye(k)[ty]-1/k).T@z
    good=((h-mu)@W.T).argmax(1)==y
    lost=((b-mu)@W.T).argmax(1)!=y
    return good,lost

def auc(s,y):
    # Probability of correctly ranking a forgotten vs retained query, ties get half credit.
    if y.all() or not y.any():
        raise ValueError('No within-cell pair')
    d=s[y,None]-s[None,~y]
    return np.mean(d>0)+.5*np.mean(d==0)

def analyze(root):
    for d in range(3):
        for o in ('SNQ','NQS','QSN'):
            with np.load(root/f'evaldata/d{d}_{o[0]}.npz') as data: x=dict(data)
            for m in 'GFCDEAB':
                with np.load(root/f'results/d{d}_{o}_{m}.npz') as out:
                    for l in (8,16,23):
                        args=x[f'fit{l}'],x['ty'],x[f'test{l}'],out[f'h{l}']
                        sc=scores(*args)
                        ok,lost=probe(*args,x['y'])
                        yield dict(method=m,draw=d,order=o,layer=l,eligible=ok.sum(),
                                   forgotten=lost[ok].sum(),**{n:auc(s[ok],lost[ok]) for n,s in sc.items()})

if __name__=='__main__':
    rows=list(analyze(Path(sys.argv[1])))
    with open('archival_auc.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for name in list(rows[0])[6:]:
        print(name,*[f"{np.mean([r[name] for r in rows if r['method']==m]):.4f}" for m in 'GFCDEAB'])
