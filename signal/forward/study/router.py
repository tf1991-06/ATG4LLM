"""Readout for compact task identification. Train on task IDs only."""
import numpy as np
from pathlib import Path
import itertools
from functools import lru_cache
from collections import OrderedDict

@lru_cache
def features(split):
 with np.load(Path('cache')/(split+'.npz'),allow_pickle=False) as z:
  f={k:z[k].astype('d') for k in z.files}
 n=len(f['length'])
 assert n%3==0
 for k in ['contrast_end','contrast_mean','pc_end','pc_mean','random_mean','random_end']:
  assert f[k].shape==(n,24,3)
 for j,k in enumerate(['vh','vz','hz']):f[k]=f['edges'][:,:,j:j+1]
 f['rank']=f['cost'][:,:,1:2]
 f['shape2']=f['tri'][:,:,:2]
 f['length']=f['length'].reshape(-1,1)
 f['norm']=f['stats'][:,:,1:2]
 f['rankH']=f['ranks'][:,:,1:2]
 f['rankZ']=f['ranks'][:,:,2:3]
 f['pair']=f['cost'][:,:,:2]
 f['semirankH']=np.concatenate([f['semiperim'],f['rankH']],-1)
 return f
def nper(f):return len(f['length'])//3
def arr(f,k,d=None):
 a=f[k]
 if d is not None:a=a.reshape(3,-1,*a.shape[1:])[:,d*64:d*64+64].reshape(192,*a.shape[1:])
 return a.reshape(len(a),-1)
def predictor(x,y,tx,method='ridge',reg=.1):
 mu=x.mean(0)
 sd=x.std(0).clip(min=1e-9)
 x=(x-mu)/sd
 tx=(tx-mu)/sd
 if method=='ridge':
  return tx@np.linalg.solve(x.T@x+len(x)*reg*np.eye(x.shape[1]),x.T@np.eye(3)[y])
 if method=='cos':
  x=x/np.linalg.norm(x,axis=1,keepdims=True).clip(min=1.e-9)
  tx=tx/np.linalg.norm(tx,axis=1,keepdims=True).clip(min=1.e-9)
  return tx@np.linalg.solve(x.T@x+len(x)*reg/x.shape[1]*np.eye(x.shape[1]),x.T@np.eye(3)[y])
 if method=='rbf':
  def ker(a,b):
   return np.exp(-np.maximum(0,(a*a).sum(1)[:,None]+(b*b).sum(1)[None]-2*a@b.T)/x.shape[1])
  return ker(tx,x)@np.linalg.solve(ker(x,x)+reg*np.eye(len(x)),np.eye(3)[y])
 raise ValueError(method)
def allscores(name,k,method='ridge',reg=.1):
 f=features('base')
 test=arr(features(name),k)
 return np.stack([predictor(arr(f,k,d),np.arange(192)//64,test,method,reg) for d in range(3)])
def check():
 print('reference train and validation only')
 n=nper(features('pilot'))
 y=np.arange(3*n)//n
 for k in ('length','random_end','pc_end','contrast_end','random_mean','pc_mean','contrast_mean','stats','norm','ranks','rank','rankH','rankZ','edges','tri','cost','shape2','pair','semirankH','vh','vz','hz','semiperim','area','product'):
  row=[]
  for m in ['ridge','rbf','cos']:
   score=allscores('pilot',k,m)
   mean=(score.argmax(2)==y).reshape(3,3,n).mean((0,2))
   row.append((round(mean.mean()*100,2),tuple(map(int,np.round(mean*100)))))
  print(k,row)
if __name__=='__main__':check()
