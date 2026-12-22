"""Five 3-value targets and one Jacobian-normalized local solver. No autodiff."""
import torch
from tri_geom import _gram
from gpublock import rms
from torch.nn import functional as F
TRAIN=64;CAL=112;BUF=32;ALPHA=(.03,.003)
def sym(k):
    v=k-k.mean(-1,keepdim=True);v=v-v.mean(-2,keepdim=True)
    return v/torch.linalg.matrix_norm(v,keepdim=True).clamp_min(1e-18)
def metric(kv,kh,kz,arm):
    d=lambda x:torch.linalg.matrix_norm(x)
    a,b,c=d(kv-kh),d(kv-kz),d(kh-kz)
    if arm=='D':return torch.stack([a,b,c],-1)
    assert arm=='E'
    s=(a+b+c)*.5
    area=(s*(s-a)*(s-b)*(s-c)).clamp_min(0).sqrt()
    rank=kh.diagonal(dim1=-1,dim2=-2).sum(-1).square()
    return torch.stack([s,area,rank],-1)
class Window:
    # The immutable part of the hidden Gram matrix is outside the common 10-axis span.
    def __init__(self,ax,v,h,arm):
        self.arm=arm
        self.Q,R=ax
        self.R=R
        if arm in 'ABC':
            R=self.R
            self.T={'A':R[:,4:7],'B':R[:,7:10],'C':R[:,1:4]-R[:,0:1]}[arm]
            h=h[:,-1:,:]
        else:
            self.kv=_gram(v)
        x=h.double();self.dim=x.shape[-1]
        self.z=x@self.Q
        self.orth=x@x.mT-self.z@self.z.mT
    def f(self,z):
        K=self.orth+z@z.mT
        scl=(K.diagonal(dim1=-1,dim2=-2)/self.dim+1.e-6).sqrt()[...,None]
        if self.arm in 'ABC':return ((z@self.T)/scl).squeeze(-2)
        Z=(z@self.R[:,:4])/scl
        return metric(self.kv,sym(K),sym(Z@Z.mT),self.arm)
    def value(self):return self.f(self.z)
    def jac(self):
        z=self.z
        if self.arm in 'ABC':
            s=((self.orth+z@z.mT)/self.dim+1.e-6).sqrt()
            r=(self.T[None,:,:]/s-z.mT*((z@self.T)/(self.dim*s.pow(3))))
            return r.transpose(1,2)[:,:,None,:]
        # Independent perturbations of the projected activations only.
        # This does not call any decoder layer or use its derivative.
        d=z.shape[1]*z.shape[2]
        eps=1e-5
        e=torch.eye(d,dtype=z.dtype,device=z.device).view(d,1,*z.shape[1:])*eps
        dd=(self.f(z+e)-self.f(z-e))/(2*eps)
        return dd.permute(1,2,0).reshape(len(z),3,*z.shape[1:])
def pack3(ax,v,h,arm):
    a=Window(ax,v,h,arm).value().float().contiguous()
    assert a.shape==(len(h),3) and a.isfinite().all()
    return a
def adjust(ax,vo,h,goal,arm,cal,cap):
    assert goal.dtype==torch.float32 and goal.shape==(len(h),3)
    window=Window(ax,vo,h,arm)
    z=window.z
    y=window.value()
    f=goal.double()-y
    J=window.jac()
    X=cal.double()
    v=vo[:,-z.size(1):].double()
    T=v.flatten(0,1)
    r=T-(T@X.T)@torch.linalg.solve(X@X.T,X)
    r=r.reshape_as(v)
    # Jacobian wrt a small forward correction in a fixed 10-D subspace.
    g=(J.transpose(2,3)@r[:,None]).flatten(2).reshape(len(v)*3,-1)
    sc=g.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    g/=sc
    G=g@g.T; G.diagonal().add_(.012)
    t=f.reshape(-1,1)/sc
    step=(torch.linalg.solve(G,t).T@g).reshape(10,-1)
    step*=min(1.,cap/max(float(step.norm()),1e-20))
    e0=float(t.norm())
    W=step.new_zeros(step.shape);e1=e0
    for a in (1.,.5,.25,.125,.0625,.03125,.015625):
        b=a*step
        rem=(window.f(z+v@b.T)-goal.double()).reshape(-1,1)/sc
        if float(rem.norm())<e1:
            W=b;e1=float(rem.norm());break
    assert W.norm()<=cap+1.e-9 and e1<=e0+1.e-9
    assert float((X@W.T).abs().max())<1.e-7
    return W,dict(pre=e0,post=e1,corr=float(W.norm()),cap=cap,hit_limit=int(W.norm()>=cap*.9999),lock=float((cal@W.float().T).abs().max()))
def target(k,y):
    return F.one_hot(y,4).double()-torch.as_tensor([1./k if i<k else 0 for i in range(4)],device=y.device)
def solve_ridge(V,T,coef):
    x=V.double()
    g=x@x.T
    g.diagonal().add_(coef*g.diagonal().mean())
    return torch.linalg.solve(g,T).T@x
def inject(m,x,h,y,k):
    # Fixed dual code vectors. Add unit length centered class directions
    # scaled by the norm of the local residual stream on training examples.
    t=target(k,y)
    factor=.025*h.double().norm(dim=1,keepdim=True)/(t@m.a.T).norm(dim=1,keepdim=True)
    return solve_ridge(x,t*factor,.012)
def teacher_final(m,x,h,y):
    z=h.double()@m.u.T
    goal=z.mean(1,keepdim=True)+rms(h.double())*(20+6*(F.one_hot(y,4).double()-.25))
    return solve_ridge(x,goal-z,.003)
def current_only(v,h,goal):
    x=v.double()
    residual=goal.double()-h.double()
    left=torch.linalg.solve(x@x.T,residual).T
    assert float(((x@x.T)@left.T-residual).abs().max())<1e-6
    return left,x
def update(m,ax,W,final,i,v,h,sel,y,k,target,old,arm):
    q=ax[i][0];qf=q.float()
    cal=sel[:CAL,-1];ix=sel[CAL:CAL+BUF]
    vo=v[ix];vc=v[cal]
    if i!=m.n-1:
        h.add_((v@W[i].T)@qf.T)
        B=inject(m,vc[:TRAIN],h[cal[:TRAIN]],y,k)
        new=(q.T@m.a)@B
        proposed=h[ix]+(vo@new.float().T)@qf.T
        size=float(new.norm())
    else:
        h.addmm_(v,final.T)
        left,right=current_only(vc,h[cal],target)
        dense=left@right
        size=float(dense.norm())
        proposed=h[ix]+vo@dense.float().T
    correction,stats=adjust(ax[i],vo,proposed,old,arm,vc,ALPHA[int(i==m.n-1)]*size)
    if i!=m.n-1:
        step=(new+correction).float()
        W[i].add_(step)
        h.add_((v@step.T)@qf.T)
    else:
        step=(dense+q@correction).float()
        final.add_(step)
        h.addmm_(v,step.T)
    stats.update(proposal=size,actual=float(step.norm()),cal=float((h[cal]-target).abs().max()) if i==m.n-1 else 0.)
    assert stats['actual']>0 and stats['lock']<.001 and stats['cal']<.02
    return h,stats
