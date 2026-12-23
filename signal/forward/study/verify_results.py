"""Independent counts and checks. Does not depend on the article's displayed numbers."""
from shared import *
from diagnostic import auc
def rows(name):
 with (R/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def one(name,**kw):
 (r,)=tuple(rr for rr in rows(name) if all(rr[k]==str(v) for k,v in kw.items()))
 return r
def check(x,y):
 assert abs(float(x)-float(y))<1e-8,(x,y)
with np.load(R/'audit.npz') as a,np.load(R/'fg.npz') as f,np.load(R/'routes.npz') as r,np.load(R/'output.npz') as s:
 for k,v in zip(('probe','choice','full'),('ok','init_choice','init_full')):
  assert np.array_equal(a[v],f['init_'+k].reshape(a[v].shape))
  er=~a['lost'] if k=='probe' else a['end_'+k]
  assert np.array_equal(er,f['G_'+k].reshape(er.shape))
  obs=one('fg_summary',metric='retention_'+k)
  for m in ('F','G'):
   keep=f['init_'+k]
   val=(keep&f[m+'_'+k]).sum(-1)/keep.sum(-1)
   check(obs[m],100*val.mean())
 assert np.array_equal(s['both_correct'],a['init_choice']&a['end_choice'])
 assert np.allclose(a['diag_half_perimeter'],f['G_half_perimeter'].reshape((9,3,256)),rtol=1e-10)
 assert np.max(a['check_half_perimeter'])<1e-5
 print('Max FP32 reconstruction error',a['check_half_perimeter'].max())
 for k in ('half_perimeter','centroid_shift','batch_combo','area'):
  v=[]
  for i,j in itertools.product(range(9),range(3)):
   ok=a['ok'][i,j]
   v.append(auc(a['diag_'+k][i,j,ok],a['lost'][i,j,ok]))
  check(np.mean(v),one('risk',metric='diag_auc',method=k)['mean'])
 for k in ('raw','all','random','half_perimeter','oriented_excess','confidence_drop'):
  kept=(a['p_'+k]*a['good']).sum(-1)/a['good'].sum(-1)
  check(one('outcomes',metric='p_retention',method=k)['mean'],100*kept.mean())
 n=0
 for row in rows('router'):
  k=row['method']
  hit=r[k].argmax(-1)==np.arange(3)[None,:,None]
  check(row['mean'],100*hit.mean())
  ok=a['init_choice'].reshape(3,3,256)
  check(one('joint',metric='argmax_joint',method=k)['mean'],100*(hit.transpose(1,0,2)&ok).mean())
  n+=1
 assert n==23
 for t in ('SNQ','NQS','QSN'):
  for i in range(3):
   picks=[x for x in rows('operating_points') if x['order']==t and int(x['draw'])==i]
   assert len(picks)==n and len(set(x['latest_kept'] for x in picks))==1
   for x in picks:assert int(x['latest_kept'])==9*int(x['latest_correct'])//10
print('Checks complete. Raw counts, retention, paired rankings and matched-accuracy operating points agree.')
