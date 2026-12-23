"""Do hidden readout failures remain visible when answer tokens are the same?"""
from shared import *
def soft(l):
 z=np.exp(l-l.max(1,keepdims=True));return z/z.sum(1,keepdims=True)
def std(v):
 return (v-v.mean())/max(v.std(),1.e-10)
def extract():
 rows=[]
 for t,d in itertools.product('SNQ',range(3)):
  with np.load(f'cache/verify_{d}_{t}_init.npz') as a,np.load(f'cache/verify_{d}_{t}_G.npz') as b:
   k=2 if t=='S' else 4
   orig=a['logit'][:,:k].astype('d');end=b['logit'][:,:k].astype('d')
   p=soft(orig);q=soft(end);m=.5*(p+q);C=p.argmax(1);idx=np.arange(len(p))
   js=.5*(p*np.log(p/m)+q*np.log(q/m)).sum(1)
   delta=end-orig
   uncertainty=1-q.max(1)
   unchanged=C==q.argmax(1)
   rows.append(dict(all=np.ones_like(unchanged),same_choice=unchanged,same_token=a['token']==b['token'],
     both_correct=unchanged&(C==idx%k),js=js,choice_drop=p[idx,C]-q[idx,C],uncertainty=uncertainty,
     logit_shift=np.linalg.norm(delta-delta.mean(1,keepdims=True),axis=1),output_combo=std(js)+std(uncertainty)))
 np.savez_compressed(R/'output.npz',**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
def run():
 with np.load(R/'audit.npz') as f:z=dict(f)
 with np.load(R/'output.npz') as f:y=dict(f)
 blk,w=resample()
 methods=['js','choice_drop','uncertainty','logit_shift','output_combo','half_perimeter','centroid_shift','negative_margin','centered_shift','batch_combo','perm_half']
 rows=[];counts=[];groups=[]
 for group in ('all','same_choice','same_token','both_correct'):
  totals={k:np.zeros(len(blk)) for k in methods}
  num=np.zeros((3,len(blk)));base=num.copy();pairs=num.copy()
  tpart={k:num.copy() for k in methods}
  for i,l in itertools.product(range(9),range(3)):
   t,d=divmod(i,3)
   flag=y[group][i]&z['ok'][i,l]
   missed=flag&z['lost'][i,l];ret=flag&~missed
   fm=np.ascontiguousarray(w[t][:,missed],dtype='d')
   rm=np.ascontiguousarray(w[t][:,ret],dtype='d')
   n=fm.sum(1);m=rm.sum(1);block=blk[:,d]
   num[t]+=n*block;base[t]+=(n+m)*block;pairs[t]+=n*m*block
   if not missed.any() or not ret.any():continue
   for k in methods:
    a=y[k][i] if k in y else z['diag_'+k][i,l]
    g=a[missed,None]-a[None,ret]
    p=(g>0)+.5*(g==0)
    tpart[k][t]+=block*np.einsum('bi,bi->b',fm@p,rm)
  assert np.all(pairs.sum(0)>0)
  for k in methods:
   totals[k]=tpart[k].sum(0)/pairs.sum(0)
  for name,ix in [('all',slice(None)),('S',[0]),('N',[1]),('Q',[2])]:
   den=base[ix].sum(0);lost=num[ix].sum(0);pc=pairs[ix].sum(0)
   assert den[0]>0 and pc[0]>0
   rate=100*lost/den
   counts.append(dict(condition=group,task=name,eligible=int(den[0]),forgotten=int(lost[0]),rate=rate[0],
      lo=stats(rate)[1],hi=stats(rate)[2],pairs=int(pc[0])))
   for k in methods:groups.append(dict(condition=group,task=name,method=k,auc=tpart[k][ix].sum(0)[0]/pc[0]))
  for k in methods:rows.append(summary(group,k,totals[k],totals['half_perimeter'],'half_perimeter'))
  print(group,'half vs JS vs centroid vs combo',*(round(totals[k][0],4) for k in ('half_perimeter','js','centroid_shift','batch_combo')),
   'gap vs JS',stats(totals['half_perimeter']-totals['js']),flush=True)
 save('output_counts.csv',counts);save('output_risk.csv',rows);save('output_groups.csv',groups)
if __name__=='__main__':
 import sys
 if '--extract' in sys.argv:extract()
 run()
