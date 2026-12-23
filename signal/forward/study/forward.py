"""Paired forward extraction. The full stream endpoints remain immutable."""
from semantic_stream import Stream,init,axes,block,idxs,torch,e,np,Path,rms,BASE,WEIGHTS,EVAL,read,score
from panels import prompts,TASKS
from safetensors.torch import load_file
import sys,time
from core24 import LAY
ORDERS=['SNQ','NQS','QSN']
def capture(m,ax,name,d,o,kind):
 t=o[0]
 pth=Path('cache')/f'{name}_{d}_{t}_{kind}.npz'
 if pth.exists():return
 data=prompts(t,name)
 if kind=='init':
  co=read(BASE/f'd{d}_{t}_start.pt')['coef']
 else:
  w=load_file(str(WEIGHTS/f'd{d}_{o}_{kind}.safetensors'))
 trace=[];start=time.time()
 for off in range(0,len(data),256):
  q=data[off:off+256]
  # Check the first eight shared inputs against the archived arrays.
  refs=m.data[t,'replication'][:8]
  p=e.pack([*q,*[x for x,_ in refs]])
  x=m.embed[p[0]]
  obs={}
  for i in range(24):
   if i==23:
    v,h=m.block(x,p,i)
   else:v,h=block(m,x,p,i)
   if kind=='init':x=h.add_((v@co[i].T)@m.a.float().T)
   elif i!=23:x=h.add_((v@w['coef'][i].T)@ax[i][0].float().T)
   else:x=h.addmm_(v,w['last'].T)
   if i in LAY:obs[f'h{i+1}']=x[p[3]].numpy().copy()
   del v,h
  tok,_,z=score(m,x)
  obs.update(token=tok.numpy(),logit=z.numpy())
  tmp=EVAL/f'd{d}_{t}.npz' if kind=='init' else EVAL.resolve().parent/'results'/f'd{d}_{o}_{kind}.npz'
  err=[]
  with np.load(tmp) as chk:
   for k,val in obs.items():
    key=k if kind!='init' or k[0]!='h' else 'test'+k[1:]
    goal=chk[key][:8]
    if k=='token':assert (val[-8:]==goal).all(),(k,val[-8:],goal)
    else:err.append(float(np.linalg.norm(val[-8:]-goal)/np.linalg.norm(goal)))
  assert max(err)<1e-3,err
  trace.append({k:v[:-8] for k,v in obs.items()})
  e.log(pth.name,off,len(p[0]),round(time.time()-start,1),max(err))
 np.savez(pth,**{k:np.concatenate([v[k] for v in trace]) for k in obs})
if __name__=='__main__':
 init()
 with torch.inference_mode():
  m=Stream();ax=axes(m)
  for name in sys.argv[1:]:
   for d in range(3):
    for o in ORDERS:
     for kind in ['init','G']:capture(m,ax,name,d,o,kind)
