from shared import *
from diagnose import compressed,ORD,LAYERS,ROOT
from diagnostic import unit,rms,gram,dist
from repair_scout import proj,ridge
import sys
def raw3(x,ty,first,last):
 h=rms(first);v=rms(last)
 ref=rms(x)
 m,U,C=proj(ref,ty)
 k=len(C);mem=np.zeros((len(h),3),dtype='f')
 mem[:,:k-1]=(h-m)@U
 orig=mem[:,:k-1].astype('d')
 shift=orig-(v-m)@U
 # old centered norm unavailable. Use a single fixed scale per layer/support.
 z=orig/np.median(np.linalg.norm(ref-m,axis=1))
 z/=np.linalg.norm(z,axis=1,keepdims=True).clip(1)
 g=unit(v-m)@U
 def A(p):
  ref=np.column_stack((C@U,np.zeros(k)))
  tail=np.column_stack((p,np.sqrt((1-(p*p).sum(1)).clip(0))))
  return gram(np.concatenate([np.broadcast_to(ref,(len(p),*ref.shape)),tail[:,None]],1))
 a=A(z);b=A(g);c=np.eye(k)
 T=gram(np.concatenate([np.broadcast_to(c,(k,k,k)),c[:,None]],1))
 old=dist(a[:,None],T[None]).argmin(1)
 d=dist(a,b)
 return shift,dict(gram_motion=d,centroid_shift=np.linalg.norm((z-g)@(U.T@C.T),axis=1),half_perimeter=.5*(d+dist(a,T[old])+dist(b,T[old])))
def extract():
 data=[]
 for o,d in itertools.product(ORD,range(3)):
  t=o[0];k=2 if t=='S' else 4
  y=np.arange(256)%k
  with np.load(ROOT/f'evaldata/d{d}_{t}.npz') as a,np.load(ROOT.joinpath('evaldata').resolve().parent/f'results/d{d}_{o}_G.npz') as b, np.load(f'cache/verify_{d}_{t}_G.npz') as q:
   for l in LAYERS:
    f=a[f'fit{l}'];ty=a['ty'];x=a[f'test{l}'];v=b[f'h{l}']
    assert len(x)==len(v)==192
    m,W=ridge(rms(f[64:]),ty[64:])
    logit=(rms(q[f'h{l}'])-m)@W
    v3,v4,r,U=compressed(f[:64],ty[:64],x,v)
    vraw,rr=raw3(f[:64],ty[:64],x,v)
    out={}
    for n,delta,risk in [('3',v3,r),('4',v4,r),('3raw',vraw,rr)]:
     for name in ['uniform','half_perimeter','centroid_shift','gram_motion']:
      score=np.zeros((6,32)) if name=='uniform' else risk[name].reshape(6,32)
      rel=np.exp(-np.clip((score-score.mean(1,keepdims=True))/score.std(1,keepdims=True).clip(1e-10),-3,3))
      coef=rel/rel.sum(1,keepdims=True)
      shift=np.einsum('bn,bnd->bd',coef,delta.reshape(6,32,-1))@(U.T@W)
      out[n+'_'+name]=(logit[None]+shift[:,None]).argmax(2)==y
    data.append(out)
 np.savez_compressed(R/'buffers.npz',**{k:np.stack([r[k] for r in data]).reshape(3,3,3,6,256) for k in data[0]})
def run():
 with np.load(R/'audit.npz') as a,np.load(R/'buffers.npz') as s:
  ok=a['good'].reshape(3,3,3,256)
  raw=~a['err'].reshape(ok.shape)
  blk,w=resample()
  detail=[];summ=[]
  for metric,elig in [('acc',None),('ret',ok)]:
   start=means(raw,blk,w,elig)
   scores={}
   for key in s:
    x=s[key]
    if not key.startswith('3raw'):assert np.array_equal(x[:,:,:,0,:].reshape(9,3,256),a['gen_'+key])
    scores[key]=means(x.mean(3),blk,w,elig)
    for j in range(6):
     outcome=x[:,:,:,j,:]
     per=outcome.mean(-1) if elig is None else (outcome*ok).sum(-1)/ok.sum(-1)
     detail.append(dict(metric=metric,method=key,buffer=j+1,score=100*per.mean()))
   for key,x in scores.items():
    for r in ['raw']+[key.split('_')[0]+'_'+suf for suf in ('uniform','centroid_shift','gram_motion')]:
     summ.append(summary(metric,key,x,start if r=='raw' else scores[r],r))
     if metric=='ret' and 'half_perimeter' in key and 'uniform' in r:
      diffs=[v['score']-u['score'] for v,u in zip([a for a in detail if a['metric']==metric and a['method']==key],[a for a in detail if a['metric']==metric and a['method']==r])]
      print(key,round(x[0],2),stats(x-scores[r]),np.round(diffs,2))
  save('buffers.csv',summ);save('buffer_details.csv',detail)
if __name__=='__main__':
 if '--extract' in sys.argv:extract()
 run()
