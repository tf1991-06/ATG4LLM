"""Generate anonymous stage-by-stage scores for routing and fixed rate operating curves."""
from router import *
KEYS=['product','rank','semiperim','area','norm','rankH','rankZ','vh','vz','hz','length','pc1','random1','contrast1','shuffled','edges','tri','cost','ranks','stats','pc_end','random_end','contrast_end']
# Fix preprocessing just once. For one-slot ablations take the first of three independently fixed axes.
def scores(name):
 for i,p in enumerate(['base',name]):
  x=features(p)
  for a in ['pc','random','contrast']:x[a+'1']=x[a+'_end'][:,:,:1]
  rng=np.random.default_rng(90711+i)
  x['shuffled']=x['rank']*x['semiperim'][rng.permutation(len(x['length']))]
 return {k:allscores(name,k) for k in KEYS}
def main():
 pred=scores('verify')
 cal=scores('pilot')
 # A single threshold from 176 old validation inputs per latest task and draw.
 # Old-old tie broken by the largest score, latest has a bias adjustable by a threshold.
 out={}
 for k in pred:
  out[k]=pred[k].reshape(3,3,-1,3)
  aa=cal[k].reshape(3,3,-1,3)
  th=np.empty((3,3))
  for d,t in itertools.product(range(3),range(3)):
   a=aa[d,t]
   diff=a[:,t]-np.delete(a,t,1).max(1)
   th[d,t]=np.quantile(diff,.1,method='lower')
  out[k+'_thr']=th
 np.savez_compressed('results/routes.npz',**out)
 print('scores',len(KEYS))
if __name__=='__main__':main()
