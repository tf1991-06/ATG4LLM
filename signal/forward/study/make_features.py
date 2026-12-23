from semantic_stream import Stream,init,axes,block,idxs,torch,e,np,Path,rms
from tri_geom import _gram
from panels import shared,cases,body
import sys,time
# Extract independent features from one neutral pass. No labels or task markers on input.
def measure(m,ax,v,h,i):
 q,r=ax[i]
 vs=v.double()
 hs=h.double()
 hs=hs/rms(hs)
 z=hs@m.u.T
 norm=lambda t:torch.linalg.matrix_norm(t)
 def dist(a,b):return norm(a-b)
 A,B,C=map(_gram,[vs,h.double(),z])
 u,w,c=dist(A,B),dist(A,C),dist(B,C)
 s=(u+w+c)/2
 ar=(s*(s-u)*(s-w)*(s-c)).clamp_min(0).sqrt()
 def eff(x):return x.diagonal(dim1=-2,dim2=-1).sum(1).square()
 rk=eff(A).clamp_min(2).log2()
 def mag(x):return x.square().mean((-1,-2)).sqrt()
 feats={'edges':[u,w,c],'tri':[s,ar,eff(B)],'cost':[s, rk,s*rk],
        'ranks':[eff(A),eff(B),eff(C)],'stats':[mag(vs),mag(h.double()),mag(z)],
        'semiperim':[s],'area':[ar],'product':[s*rk]}
 # fixed contrasts, random and PCA readouts from v1.3
 ans={k:torch.stack(x,-1) for k,x in feats.items()}
 for mode,x in [('end',hs[:,-1]),('mean',hs.mean(1))]:
  f=x@q@r
  ans['contrast_'+mode]=f[:,1:4]-f[:,0:1]
  ans['random_'+mode]=f[:,4:7]
  ans['pc_'+mode]=f[:,7:10]
 return {k:v.float().numpy() for k,v in ans.items()}
def run(m,ax,name):
 pth=Path('cache')/(name+'.npz')
 if pth.exists():return
 data=cases(name)
 lines=[shared(x,t) for t,x in data]
 start=time.time()
 out={}
 for off in range(0,len(lines),192):
  p=e.pack(lines[off:off+192]);x=m.embed[p[0]]
  cur=[]
  for i in range(24):
   v,x=block(m,x,p,i)
   sub=idxs(p,i)
   cur.append(measure(m,ax,v[sub],x[sub],i))
   del v
  for k in cur[0]:out.setdefault(k,[]).append(np.stack([a[k] for a in cur],axis=1))
  e.log(name,off,len(p[0]),round(time.time()-start,1))
 out={k:np.concatenate(v) for k,v in out.items()}
 out['length']=np.array([len(body(x,t)) for t,x in data])
 np.savez_compressed(pth,**out)
if __name__=='__main__':
 init()
 with torch.inference_mode():
  m=Stream();ax=axes(m)
  for name in sys.argv[1:]:run(m,ax,name)
