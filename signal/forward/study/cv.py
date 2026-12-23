from router import *
f=features('base')
def cross(k,m='ridge',reg=.1):
 x=arr(f,k)
 y=np.arange(len(x))//192
 folds=(np.arange(len(x))%192)//64
 a=[]
 for d in range(3):
  for j in range(3):
   if j==d:continue
   pred=predictor(x[folds==d],y[folds==d],x[folds==j],m,reg)
   a.append((pred.argmax(1)==y[folds==j]).reshape(3,-1).mean(1))
 return np.mean(a,0)
for k in f:
 print('%-15s'%k,*(np.round(cross(k,m).mean()*100,1) for m in ('ridge','rbf','cos')),np.round(cross(k)*100))
