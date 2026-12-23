from repair_scout import *
def helper(vals,roll=0):
 fit,ty,first,last,y=vals
 m,U,C=proj(rms(fit[:64]),ty[:64])
 b,W=ridge(rms(fit[64:]),ty[64:])
 h0=rms(first);h1=rms(last)
 ids=np.roll(np.arange(len(first)),roll*32);mem=ids[:32];idx=ids[32:]
 old=unit(h0-m)@U; new=unit(h1-m)@U
 q=old[mem];r=new[mem];t=new[idx]
 v=np.linalg.norm(h1[idx]-m,axis=1,keepdims=True)
 l0=(h0[idx]-b)@W
 l1=(h1[idx]-b)@W
 cond=l0.argmax(1)==y[idx]
 risk=scores(fit[:64],ty[:64],first[mem],last[mem])
 risk['uniform']=np.zeros(32)
 risk['excess']=risk['half_perimeter']-risk['initial_template']
 risk['diff']=risk['final_template']-risk['initial_template']
 def calc(h):
  hit=h.argmax(1)==y[idx]
  return [hit[cond].mean(),hit.mean()]
 out={'raw':calc(l1)}
 for method,s in risk.items():
  if method=='area':continue
  z=(s-s.mean())/max(s.std(),1.e-9)
  for gain in ([-1.,1.] if method!='uniform' else [0.]):
   w=np.exp(gain*z.clip(-3,3))[:,None]; w/=w.sum()
   x0=(q*w).sum(0); x1=(r*w).sum(0)
   raw=x0-x1
   gram=(r-x1).T@(w*(r-x1)); cross=(r-x1).T@(w*(q-x0))
   corr=(q-x0).T@(w*(q-x0))
   form=[('bias',t+raw),('vol',x0+(t-x1)*np.sqrt(np.trace(corr)/np.trace(gram))),('diagonal',x0+(t-x1)*np.sqrt(corr.diagonal()/gram.diagonal()))]
   for ss in [.1,1.]:
    diag=ss*gram.trace()/len(gram)*np.eye(len(gram))
    form.append(('ridge'+str(ss), x0+(t-x1)@np.linalg.solve(gram+diag,cross+diag)))
   for alg,rec in form:
    out[alg,gain,method]=calc(l1+(rec-t)*v@(U.T@W))
 return out
if __name__=='__main__':
 out=defaultdict(list)
 for o,d,l in itertools.product(('SNQ','NQS','QSN'),range(3),[8,16,23]):
  vals=load(d,o,l)
  for s in [0,1,2]:
   for k,v in helper(vals,s).items():out[k].append(v)
 a={k:np.array(v).mean(0)*100 for k,v in out.items()}
 print('Raw',a['raw'])
 for mode in ('bias','vol','diagonal','ridge0.1','ridge1.0'):
  for w in (-1.,1.):
   row={k[-1]:v for k,v in a.items() if k[:2] in [(mode,w),(mode,0.)]}
   print(mode,w,'best',[(k,v.round(2).tolist()) for k,v in sorted(row.items(),key=lambda x:-x[1][0])[:2]],'uni',row['uniform'].round(2),'h',row['half_perimeter'].round(2),'cos',row['centroid_shift'].round(2))
