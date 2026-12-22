"""Three scalars per old example and layer. No gradient graph or backward pass."""
from feature3 import Window, sym, metric, axes, torch, np, rms, _gram
from core24 import codes, NCLASS
import math
def encode(gold, raw):
    # Fractional part encodes the signed class margin. Gold uses 2 bits of precision.
    out=raw.float().contiguous().clone()
    out[:,0]=(gold.double() + .5+torch.atan(raw[:,0]/4.)/math.pi).float()
    y,a=decode(out)
    assert torch.equal(gold,y) and out.isfinite().all()
    return out, (a-raw).abs().amax(0)
def decode(o):
    assert o.dtype==torch.float32 and o.ndim==2 and o.shape[1]==3
    a=o.double()
    y=a[:,0].floor().long()
    a[:,0]=4*torch.tan(math.pi*(a[:,0]-y-.5))
    return y,a

def legal(k,y):
    assert ((y>=0)&(y<k)).all()
    return torch.arange(4)<k[:,None]

class Mode:
    def __init__(self,m,ax,v,h,k,y,arm):
        self.m=m
        self.k=k;self.y=y; self.arm=arm
        self.mask=legal(k,y)
        self.q,self.r=ax
        self.x=h.double()
        self.z=self.x@self.q
        self.tail=self.x[:,-1]-self.z[:,-1]@self.q.T
        if arm=='F':
            self.area=Window(ax,v,h,'E')
        assert arm in ('F','G','H')
    def outside(self,x):
        # Exact maximum over all non-legal words. Include C,D for binary tasks.
        norm=(x/rms(x)*(1+self.m.g)).float()
        logits=norm@self.m.embed.T
        logits[:,codes]=logits[:,codes].masked_fill(self.mask,-torch.inf)
        ids=logits.argmax(1)
        row=self.m.embed[ids].double()*(1+self.m.g)
        return row,ids
    def parts(self,z):
        x=self.tail+z[:,-1]@self.q.T
        scale=rms(x)
        scores=(z[:,-1]@self.r[:,:4])/scale
        valid=scores.masked_fill(~self.mask,-torch.inf)
        best=valid.argmax(1)
        rival=valid.scatter(1,self.y[:,None],-torch.inf).argmax(1)
        row,ids=self.outside(x)
        outside=(row*x).sum(1)/scale[:,0]
        i=torch.arange(len(x))
        gold=scores[i,self.y]; top=scores[i,best]; other=scores[i,rival]
        aux=self.area.f(z)[:,1] if self.arm=='F' else gold if self.arm=='G' else gold*0
        a=torch.stack([gold-other,aux,top-outside],1)
        return a,(row,ids,best,rival,scale)
    def value(self):return self.parts(self.z)[0]
    def jac(self):
        # Piecewise derivative of the two active margins. No layer-to-layer derivatives.
        val,(row,ids,best,rival,s)=self.parts(self.z)
        r=self.r[:,:4].T
        w=torch.stack((r[self.y]-r[rival],r[self.y],r[best]-row@self.q),1)
        j=self.z.new_zeros(len(row),3,*self.z.shape[1:])
        j[:,:,-1]=w/s[:,None,:]-val[:,:,None]*self.z[:,None,-1]/(self.x.size(2)*s[:,None,:]**2)
        if self.arm=='F':j[:,1]=self.area.jac()[:,1]
        if self.arm=='H':j[:,1]=0
        return val,j

def store3(m,ax,v,h,k,y,arm):
    a=Mode(m,ax,v,h,k,y,arm).value()
    return encode(y,a)

def protect(m,ax,v,h,k,old,arm,cal,cap):
    y,goal=decode(old)
    w=Mode(m,ax,v,h,k,y,arm)
    a,j=w.jac()
    X=cal.double()
    v=v.double()
    T=v.flatten(0,1)
    r=T-(T@X.T)@torch.linalg.solve(X@X.T,X)
    r=r.reshape_as(v)
    g=(j.transpose(2,3)@r[:,None]).flatten(2).reshape(len(v)*3,-1)
    sc=g.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    g/=sc
    G=g@g.T;G.diagonal().add_(.012)
    t=(goal-a).reshape(-1,1)/sc
    step=(torch.linalg.solve(G,t).T@g).reshape(10,-1)
    step*=min(1.,cap/max(float(step.norm()),1e-20))
    e0=float(t.norm());W=step.new_zeros(step.shape);e1=e0;end=a
    for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
        b=alpha*step
        trial=w.parts(w.z+v@b.T)[0]
        rem=(trial-goal).reshape(-1,1)/sc
        if float(rem.norm())<e1:
            W=b;e1=float(rem.norm());end=trial
            break
    assert W.norm()<=cap+1.e-9 and e1<=e0+1.e-9
    assert float((X@W.T).abs().max())<1.e-7
    stats=dict(pre=e0,post=e1,corr=float(W.norm()),cap=cap,hit_limit=int(W.norm()>=cap*.9999),lock=float((cal@W.float().T).abs().max()))
    for k,b in [('pre',a),('post',end)]:
        for nm,num in zip(('semantic','aux','format'),(b-goal).abs().mean(0)):
            stats[k+'_'+nm]=float(num)
    return W,stats
