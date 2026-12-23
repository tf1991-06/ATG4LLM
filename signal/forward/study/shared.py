import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
 os.environ[k]='1'
from pathlib import Path
import csv,itertools,json
import numpy as np
R=Path('results')
def save(path,rows):
 rows=list(rows)
 with (R/path).open('w',newline='') as fp:
  wr=csv.DictWriter(fp,list(rows[0]),lineterminator='\n')
  wr.writeheader();wr.writerows(rows)
def stats(x):
 z=np.array(x)
 a=np.quantile(z[1:],[.0125,.9875])
 return tuple(map(float,[z[0],*a]))
def summary(name,k,x,ref,refname):
 a,lo,hi=stats(x)
 delta,b,c=stats(x-ref)
 return dict(metric=name,method=k,mean=a,lo=lo,hi=hi,ref=refname,diff=delta,diff_lo=b,diff_hi=c)
def resample(n=256,B=10000):
 rng=np.random.default_rng(23122026)
 blk=np.vstack([np.ones(3),rng.multinomial(3,np.full(3,1/3),B)]).astype(np.int16)
 w=np.ones((3,B+1,n),dtype=np.int16)
 for i,k in enumerate((2,4,4)):
  for c in range(k):w[i,1:,c::k]=rng.multinomial(n//k,np.full(n//k,k/n),B)
 return blk,w
def means(d,blk,w,elig=None):
 # [task,draw,layer,item] with equal cell averages and shared resampling
 out=np.zeros(len(blk))
 if d.ndim==3:d=d[:,:,None,:]
 if elig is None:elig=np.ones_like(d)
 elif elig.ndim==3:elig=elig[:,:,None,:]
 for t in range(3):
  den=np.einsum('bn,dln->bdl',w[t],elig[t].astype(float),optimize=True)
  num=np.einsum('bn,dln->bdl',w[t],(d[t]*elig[t]).astype(float),optimize=True)
  assert np.min(den)>0
  out+=((num/den).mean(-1)*blk).sum(1)/9
 return 100*out
