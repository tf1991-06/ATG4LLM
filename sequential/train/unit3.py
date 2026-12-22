"""Independent numerical checks for the five targets and common solver."""
from feature3 import *
def explicit(ax,v,h,arm):
    Q,R=ax
    U=(Q@R).T
    def gram(x):
        X=x-x.mean(1,keepdim=True)
        G=X@X.mT
        return G/G.norm(dim=(1,2),keepdim=True)
    h=h.double()
    Z=(h/rms(h))@U.T
    if arm=='A':return Z[:,-1,4:7]
    if arm=='B':return Z[:,-1,7:10]
    if arm=='C':return Z[:,-1,1:4]-Z[:,-1,:1]
    p=gram(v.double());q=gram(h);r=gram(Z[:,:,:4])
    sides=torch.stack([(p-q).norm(dim=(1,2)),(p-r).norm(dim=(1,2)),(q-r).norm(dim=(1,2))],1)
    if arm=='D':return sides
    vectors=torch.stack([(p-q).flatten(1),(r-q).flatten(1)],1)
    area=torch.linalg.det(vectors@vectors.mT).sqrt()*.5
    val=torch.linalg.eigvalsh(q)
    ratio=val.sum(1).square()/val.square().sum(1)
    return torch.stack([sides.sum(1)*.5,area,ratio],1)
def test():
    torch.set_num_threads(1)
    torch.manual_seed(819)
    arr=np.load(BASE/'axes.npz')
    for k in METHODS:
        for i in [0,7,15,22,23]:
            V=torch.randn(32,8,3584,dtype=torch.double)
            x=torch.randn(32,8,1024,dtype=torch.double)*.36
            y=x+torch.randn_like(x)*.02
            A=torch.randn(112,3584).float()
            U=torch.from_numpy(arr['U'])
            ax=torch.linalg.qr(torch.vstack([U,*torch.from_numpy(arr['axes'][i]).double()]).T)
            goal=pack3(ax,V,x,k)
            w=Window(ax,V,y,k)
            assert torch.allclose(w.value(),explicit(ax,V,y,k),atol=1e-10,rtol=1e-10)
            J=w.jac()
            d=torch.randn(32,8,10,dtype=torch.double)
            delta=d@ax.Q.T
            expected=(J*d[:,None,-J.shape[2]:]).sum((2,3))
            eps=2e-6
            found=(explicit(ax,V,y+eps*delta,k)-explicit(ax,V,y-eps*delta,k))/(2*eps)
            assert (expected-found).abs().max()<1e-6,(k,(expected-found).abs().max())
            B,rec=adjust(ax,V,y,goal,k,A,.05)
            assert rec['post']<rec['pre'] and rec['lock']<.001 and B.norm()<=.0500001
            assert goal.numel()*4==384
        print('PASS',k,'five layers, direct target, derivative, correction budget, lock')
if __name__=='__main__':
    init()
    with torch.inference_mode():test()
