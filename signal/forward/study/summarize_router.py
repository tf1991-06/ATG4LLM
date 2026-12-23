"""Task prediction + joint task/answer retention from identical task experts."""
from shared import *
from handoff import KEYS
def tasktable(z,blk,w):
 out={}; rows=[]
 for k in KEYS:
  hit=(z[k].argmax(-1)==np.arange(3)[None,:,None]).transpose(1,0,2)
  out[k]=means(hit,blk,w)
  for i,t in enumerate('SNQ'):
   rows.append(dict(method=k,task=t,accuracy=100*hit[i].mean(),correct=hit[i].sum(),n=hit[i].size))
 save('tasks.csv',rows)
 save('router.csv',(summary('routing',k,v,out['rank'],'rank') for k,v in out.items()))
 save('router_contrasts.csv',(summary('routing','product',out['product'],v,k) for k,v in out.items()))
 print('task routing product vs. rank',stats(out['product']),stats(out['rank']),stats(out['product']-out['rank']))
def joint(z,ans,blk,w):
 n=w.shape[-1];B=len(blk)
 ok=ans['init_choice'].reshape(3,3,n)
 full=ans['init_full'].reshape(3,3,n)
 ref={}
 rows=[]
 per=[]
 for key in KEYS:
  logits=z[key]
  thresholds=z[key+'_thr']
  blind=(logits.argmax(-1)==np.arange(3)[None,:,None]).transpose(1,0,2)
  metrics={'argmax_joint':means(blind&ok,blk,w),'argmax_full':means(blind&full,blk,w),
           'argmax_ret':means(blind,blk,w,ok),'oracle_joint':means(ok,blk,w),'oracle_full':means(full,blk,w)}
  # An operating curve for the 3rd task. Latest expert may be preferred if margins are weak.
  tied=np.random.default_rng(2266).uniform(-1e-10,1e-10,(3,3,n))
  arrays={k:np.zeros(B) for k in ('fixed_new','fixed_ret','roc_new','roc_ret','roc_share','roc_full_ret','roc_full_new')}
  for d,t in itertools.product(range(3),range(3)):
   m=(t+1)%3;new=(t+2)%3
   a=logits[d]
   diff=a[:,:,new]-np.maximum(a[:,:,t],a[:,:,m])+tied[d]
   choose=(a[t,:,t]>a[t,:,m])|((a[t,:,t]==a[t,:,m])&(t<m))
   wo=w[t];wn=w[new]
   good=ok[t,d]; gn=ok[new,d]
   den=wo@good.astype('d')
   df=wo@full[t,d].astype('d')
   assert (den>0).all() and (df>0).all()
   theta=thresholds[d,new]
   # Reference rate uses current expert correct examples, no old outcomes enter the threshold.
   order=np.argsort(-diff[new])
   xi=order[gn[order]]
   cnt=np.cumsum(wn[:,xi],1,dtype=np.int32)
   eligible=cnt[:,-1]
   keep=(9*eligible)//10
   assert np.all(keep>0)
   cut=diff[new,xi[(cnt>=keep[:,None]).argmax(1)]]
   sel=(diff[t][None,:]<cut[:,None])&choose
   seln=(diff[new][None,:]>=cut[:,None])
   assert ((seln[0]&gn).sum()==keep[0])
   q={'fixed_new':(wn@((diff[new]>=theta)&gn).astype('d'))/n,
      'fixed_ret':(wo@((diff[t]<theta)&choose&good).astype('d'))/den,
      'roc_new':keep/n,'roc_share':keep/eligible,
      'roc_ret':((sel&good)*wo).sum(1)/den,
      'roc_full_ret':((sel&full[t,d])*wo).sum(1)/df,
      'roc_full_new':((seln&full[new,d])*wn).sum(1)/n}
   per.append(dict(method=key,draw=d,order=('SNQ','NQS','QSN')[t],old_correct=good.sum(),
                   latest_correct=gn.sum(),latest_kept=keep[0],old_kept=(sel[0]&good).sum(),**{a:100*v[0] for a,v in q.items()}))
   for a,v in q.items():arrays[a]+=100*blk[:,d]*v/9
  metrics.update(arrays)
  ref[key]=metrics
 for key,a in ref.items():
  assert np.array_equal(a['roc_new'],ref['rank']['roc_new'])
  for k,x in a.items():rows.append(summary(k,key,x,ref['rank'][k],'rank'))
 save('joint.csv',rows)
 save('operating_points.csv',per)
 save('joint_contrasts.csv',(summary(k,'product',ref['product'][k],v,k0) for k0,a in ref.items() for k,v in a.items()))
 print('product outcomes', {k:round(v[0],2) for k,v in ref['product'].items()})
 print('matched legal retention vs rank',stats(ref['product']['roc_ret']-ref['rank']['roc_ret']))
if __name__=='__main__':
 import sys
 with np.load(R/'routes.npz') as z:
  blk,w=resample()
  if '--joint-only' not in sys.argv:tasktable(z,blk,w)
  if '--tasks-only' not in sys.argv:
   with np.load(R/'audit.npz') as a:joint(z,dict(a),blk,w)
