"""Compute paired uncertainty from label-free scores and independent probe outcomes."""
from shared import *
from diagnostic import auc
def curve(s,lost,w):
 # Repeated Bernoulli rankings in a fixed cell. Compare each pair once, then weight ties by 1/2.
 f=np.ascontiguousarray(w[:,lost],dtype=np.float64)
 r=np.ascontiguousarray(w[:,~lost],dtype=np.float64)
 delta=s[lost,None]-s[None,~lost]
 pair=(delta>0)+.5*(delta==0)
 num=np.einsum('bi,bi->b',f@pair,r)
 with np.errstate(invalid='ignore'):
  return num/(f.sum(1)*r.sum(1))

TASKS='SNQ'
LAYERS=(8,16,23)
def risks(z,blk,w):
 rows=[];cells=[];ranks=[]
 for pre,okey,ekey in [('diag_','ok','lost'),('sep_','good','err')]:
  ok=z[okey];err=z[ekey]
  vals={key[len(pre):]:v for key,v in z.items() if key.startswith(pre)}
  tot={key:np.zeros(len(blk)) for key in vals}
  for i,j in itertools.product(range(9),range(3)):
   t,d=divmod(i,3)
   flag=ok[i,j]
   lost=err[i,j][flag]
   event=flag&err[i,j]
   wt=blk[:,d]
   weights=w[t][:,flag]
   base=dict(mode=pre[:-1],task=TASKS[t],draw=d,layer=LAYERS[j],eligible=int(flag.sum()),forgotten=int(lost.sum()))
   n=len(flag);k=int(.2*n)
   for name,s in vals.items():
    f=s[i,j]
    y=curve(f[flag],lost,weights)
    assert abs(y[0]-auc(f[flag],lost))<1e-10
    tot[name]+=np.where(wt==0,0,y*wt)/27
    count=int(event[np.argsort(-f,kind='stable')[:k]].sum())
    cells.append(dict(**base,method=name,auc=y[0],k=k,hits=count,precision=100*count/k,recall=100*count/event.sum()))
   cells.append(dict(**base,method='uniform',auc=.5,k=k,hits=k*event.mean(),precision=100*event.mean(),recall=100*k/n))
  for name,x in tot.items():
   half=tot['half_perimeter']
   keep=np.isfinite(x)&np.isfinite(half)
   assert keep[0] and keep.sum()>.98*len(keep)
   row=summary(pre+'auc',name,x[keep],half[keep],'half_perimeter')
   rows.append(dict(**row,valid=int(keep.sum()-1)))
   if name=='centroid_shift':print(pre, 'half, centroid, gap',stats(half[keep]),stats(x[keep]),stats(half[keep]-x[keep]),'valid',keep.sum()-1,flush=True)
  for method in [*vals,'uniform']:
   use=[c for c in cells if c['mode']==pre[:-1] and c['method']==method]
   rec=dict(mode=pre[:-1],method=method)
   for k in ('auc','k','hits','precision','recall'):
    rec[k]=np.mean([r[k] for r in use])
   ranks.append(rec)
 save('risk.csv',rows);save('risk_cells.csv',cells);save('audit_20.csv',ranks)
 out=[]
 for group in ('task','draw','layer'):
  for key in sorted(set(r[group] for r in cells)):
   for mode,method in sorted(set((r['mode'],r['method']) for r in cells)):
    rec=[r for r in cells if r[group]==key and r['method']==method and r['mode']==mode]
    out.append(dict(group=group,level=key,mode=mode,method=method,auc=np.mean([r['auc'] for r in rec])))
 save('risk_groups.csv',out)
def readouts(z,blk,w):
 def mean(a,ok=None):
  r=lambda x:x.reshape((3,3)+x.shape[1:])
  return means(r(a),blk,w,None if ok is None else r(ok))
 rows=[];pairs=[];ref={}
 for ok,e,name in [('ok','lost','probe128'),('good','err','probe64')]:
  ref[name]=[z[ok],~z[e]]
 for name in ('choice','full'):
  ref[name]=[z['init_'+name],z['end_'+name]]
 for name,(start,last) in ref.items():
  first=mean(start);end=mean(last);ret=mean(last,start)
  rows.append(summary('before',name,first,first,'before'))
  rows.append(summary('after',name,end,first,'before'))
  rows.append(summary('retention',name,ret,ret*0+100,'all'))
 for pre in ['p_','gen_']:
  for label,ok in [('accuracy',None),('retention',z['good'])]:
   vals={key[len(pre):]:mean(a,ok) for key,a in z.items() if key.startswith(pre)}
   for key,x in vals.items():
    rows.append(summary(pre+label,key,x,vals['raw'],'raw'))
   for key in (['half_perimeter','oriented_excess'] if pre=='p_' else ['3_half_perimeter','4_half_perimeter']):
    for name,v in vals.items():
     pairs.append(summary(pre+label,key,vals[key],v,name))
    b='random' if pre=='p_' else key[0]+'_uniform'
    print(pre,label,key,'raw, patched, vs '+b,stats(vals['raw']),stats(vals[key]),stats(vals[key]-vals[b]),flush=True)
 save('outcomes.csv',rows);save('readout_contrasts.csv',pairs)
if __name__=='__main__':
 with np.load(R/'audit.npz') as f:z=dict(f)
 blk,w=resample()
 readouts(z,blk,w)
 risks(z,blk,w)
