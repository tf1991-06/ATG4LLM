"""Five 3-value targets and one Jacobian-normalized local solver. No autodiff."""
from infra import *
from tri_geom import _gram
import math
METHODS='ABCDE'
def axes(m):
    a=np.load(BASE/'axes.npz')
    assert np.allclose(a['U'],m.u.numpy(),rtol=0,atol=1.e-10)
    out=[]
    for v in torch.from_numpy(a['axes']).double():
        U=torch.vstack((m.u,*v))
        Q,R=torch.linalg.qr(U.T)
        assert R.diagonal().abs().min()>.1
        out.append((Q.contiguous(),R.contiguous()))
    return out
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
        e=torch.eye(d,dtype=z.dtype).view(d,1,*z.shape[1:])*eps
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
