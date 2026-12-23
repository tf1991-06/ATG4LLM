from repair_scout import *
def analyze(o,d,l):
 fit,ty,first,last,y=load(d,o,l)
 m,U,C=proj(rms(fit[:64]),ty[:64])
 b,W=ridge(rms(fit[64:]),ty[64:])
 h=rms(first);v=rms(last); old=(h-b)@W;new=(v-b)@W
 init=old.argmax(1)==y; fin=new.argmax(1)==y
 risk=scores(fit[:64],ty[:64],first,last)
 risk['combo']=sum((a-a.mean())/a.std().clip(1e-8) for a in (risk['centroid_shift'],risk['negative_margin']))
 after=unit(v-m)
 before=unit(h-m)
 shift=((before-after)@U)@(U.T@W)*np.linalg.norm(v-m,axis=1,keepdims=True)
 Y=(new+shift).argmax(1)==y
 for count in [38,96]:
  for k,r in risk.items():
   idx=np.argsort(-r)[:count]
   use=np.zeros(len(r),bool);use[idx]=True
   keep=np.where(use,Y,fin)
   yield (count,k), np.array([keep[init].mean(),keep.mean(),(init&~fin)[idx].mean(),((Y.astype(float)-fin)*init)[idx].mean()])
  yield (count,'random'), np.array([(Y[init].mean()-fin[init].mean())*count/len(fin)+fin[init].mean(), (Y.mean()-fin.mean())*count/len(fin)+fin.mean(), (init&~fin).mean(),((Y.astype(float)-fin)*init).mean()])
 yield (0,'raw'),np.r_[fin[init].mean(),fin.mean(),0,0]
 yield (len(h),'all'),np.r_[Y[init].mean(),Y.mean(),0,0]
if __name__=='__main__':
 out=defaultdict(list)
 for o,d,l in itertools.product(('SNQ','NQS','QSN'),range(3),[8,16,23]):
  for k,v in analyze(o,d,l):out[k].append(v)
 for k,v in out.items():print(k,np.round(np.mean(v,axis=0)*100,2))
