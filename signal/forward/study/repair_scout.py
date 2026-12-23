"""Exploratory replay correction using archived v1.3 outputs only."""
from diagnostic import *
from pathlib import Path
from collections import defaultdict
import itertools
DATA=(Path(__file__).resolve().parent/'evaldata').resolve().parent
def load(d,o,l):
 t=o[0]
 with np.load(DATA/f'evaldata/d{d}_{t}.npz') as a,np.load(DATA/f'results/d{d}_{o}_G.npz') as z:
  return [a[f'fit{l}'],a['ty'],a[f'test{l}'],z[f'h{l}'],a['y']]
def proj(x,ty):
 k=int(ty.max()+1)
 mu=x.mean(0)
 centers=unit(np.stack([x[ty==i].mean(0) for i in range(k)])-mu)
 U=np.linalg.qr(centers[:-1].T)[0]
 return mu,U,centers
def ridge(x,y):
 k=int(y.max()+1)
 m=x.mean(0)
 g=(x-m)@(x-m).T
 W=(x-m).T@np.linalg.solve(g+.1*np.eye(len(g))*np.trace(g)/len(g),np.eye(k)[y]-1/k)
 return m,W
def scout(vals,roll=0):
 fit,ty,first,last,y=vals
 split=64;replay=32
 f=rms(fit[:split])
 m,U,C=proj(f,ty[:split])
 b,W=ridge(rms(fit[split:]),ty[split:])
 a=np.roll(np.arange(len(first)),replay*roll)
 mem=a[:replay];idx=a[replay:]
 h0=rms(first);h1=rms(last)
 p0,p1=[(x[idx]-b)@W for x in [h0,h1]]
 correct=p0.argmax(1)==y[idx]
 scores0=scores(fit[:split],ty[:split],first[mem],last[mem])
 scores0['combo'] = sum((a-a.mean())/a.std().clip(1.e-8) for a in (scores0['centroid_shift'],scores0['negative_margin']))
 scores0['uniform']=np.ones(replay)
 old=(h0[mem]-m)@U
 new=(h1[mem]-m)@U
 residual=(old-new)@(U.T@W)
 v=unit(h1-m);Z=v[mem]; P=v[idx]
 data={}
 def save(p,k):
  yh=p.argmax(1)==y[idx]
  data[k]=(yh[correct].mean(),yh.mean())
 save(p1,'none')
 save(p0,'before')
 for mode in ('mean','kernel','coskernel','affine'):
  if mode=='mean':ker=np.ones((len(v),len(mem)))
  if mode=='kernel':ker=v@Z.T
  if mode=='coskernel':ker=(v@Z.T)**2
  if mode=='affine':ker=1+v@Z.T
  for method,sv in scores0.items():
   u=(sv-sv.mean())/sv.std().clip(1e-8)
   for regular in (.1,1.):
    for c in (-1.,0.,1.):
     if (c==0)!=(method=='uniform'):continue
     w=np.exp(c*u.clip(-3,3));w/=w.mean()
     coef=np.linalg.solve(ker[mem]+regular*np.diag(1/w),residual)
     save(p1+ker[idx]@coef,(mode,regular,c,method))
 return data
if __name__=='__main__':
 out=defaultdict(list)
 for o,d,l in itertools.product(('SNQ','NQS','QSN'),range(3),[8,16,23]):
  vals=load(d,o,l)
  for s in [0,1,2]:
   for k,v in scout(vals,s).items():out[k].append(v)
 a={k:np.array(v).mean(0)*100 for k,v in out.items()}
 print('original, before',a['none'],a['before'])
 for mode in ('mean','kernel','coskernel','affine'):
  for r in (.1,1.):
   for w in (-1.,1.):
    row={k[-1]:v for k,v in a.items() if k[:3] in [(mode,r,w),(mode,r,0.)]}
    print(mode,r,w,'best',[(k,v.round(2).tolist()) for k,v in sorted(row.items(),key=lambda x:-x[1][0])[:2]],'uni',row['uniform'].round(2),'h',row['half_perimeter'].round(2),'cos',row['centroid_shift'].round(2))
