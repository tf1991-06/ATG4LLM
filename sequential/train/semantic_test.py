"""CPU-only synthetic tests. Run with bash run.sh test.
No actual model weights, documents or tokenizer are loaded for these tests.
"""
from sample import IDS
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

# Keep the real core24.rms and the production feature code. Stub only unused
# feed-forward kernels, data setup and tokenizer imports to avoid their memory.

_stub = SimpleNamespace()
with patch.dict("sys.modules", engine=_stub, fast=_stub):
    from semantic import Mode, encode, decode, store3, protect

DT = torch.float64
def basis(m):
    u = m.embed[IDS].double()*(1+m.g)
    return torch.linalg.qr(torch.vstack([u,torch.randn(6,u.shape[1],dtype=DT)]).T)

def gram(x):
    c = torch.eye(x.shape[1],dtype=DT)-1/x.shape[1]
    g = c@(x@x.mT)@c
    return g / torch.linalg.matrix_norm(g, keepdim=True)

def direct(m, v, h, k, y, arm):
    # Explicit centered Gram matrices and a determinant for the area,
    # exhaustive per-document vocabulary scans for the two margins.
    assert h.shape[1]==v.shape[1]==8
    z = (h/torch.sqrt(h.square().mean(-1,keepdim=True)+1.e-6)*(1+m.g))@m.embed.double().T
    a,b,c = gram(v.double()),gram(h),gram(z[:,:,IDS])
    p = torch.stack([(a-b).flatten(1),(c-b).flatten(1)],1)
    area = .5*torch.linalg.det(p@p.mT).sqrt()
    ref = []
    for i,(n,g) in enumerate(zip(k.tolist(),y.tolist())):
        last = z[i,-1]
        allowed = IDS[:n]
        alt = [a for a in allowed if a!=IDS[g]]
        outside = [j for j in range(len(last)) if j not in allowed]
        mid = {"F":area[i],"G":last[IDS[g]],"H":area.new_zeros(())}[arm]
        ref.append(torch.stack([last[IDS[g]]-last[alt].max(),mid,last[allowed].max()-last[outside].max()]))
    return torch.stack(ref)

def mask_test():
    # Force the maximum outside A/B to be C or D. The same examples with
    # A/B/C/D allowed instead must select the very last and first vocab IDs.
    m = SimpleNamespace(embed=torch.zeros(248320,16),g=torch.zeros(16))
    m.embed[IDS,:4]=torch.eye(4)
    m.embed[-1,4]=1.
    m.embed[0,5]=1.
    h = torch.randn(4,8,16,dtype=DT)
    h[:,-1,:6]=torch.tensor([[4.,2.,8.,5.,7.,1.],[2.,4.,3.,9.,1.,7.]]*2)
    v = torch.randn(4,8,32,dtype=DT)
    k = torch.tensor([2,2,4,4]); y = torch.tensor([1,1,2,1])
    w = Mode(m,basis(m),v,h,k,y,"F")
    val,(_,idx,win,rival,_) = w.parts(w.z)
    assert idx.tolist()==[IDS[2],IDS[3],248319,0]
    assert win.tolist()==[0,1,2,3] and rival.tolist()==[0,0,3,3]
    expected=torch.tensor([[-2,-4],[2,-5],[3,1],[-5,2]],dtype=DT)
    expected/=torch.sqrt(h[:,-1].square().mean(-1,keepdim=True)+1.e-6)
    assert torch.allclose(val[:,[0,2]],expected,atol=1.e-11,rtol=0)
    print("PASS full-vocabulary mask (248320), both binary and four-class cases")

def codec_test():
    gold=torch.arange(4).repeat_interleave(1025)
    value=torch.randn(len(gold),3,dtype=DT)
    value[:,0]=torch.linspace(-128,128,1025,dtype=DT).repeat(4)
    mem,err=encode(gold,value)
    recovered,decoded=decode(mem)
    assert torch.equal(recovered,gold)
    assert torch.equal(decoded[:,1:],value[:,1:].float().double())
    assert torch.equal(decoded[:,0].sign(),value[:,0].sign())
    assert mem.untyped_storage().nbytes()==12*len(gold)
    assert float(err[0])<.0017
    assert torch.equal((decoded-value).abs().amax(0),err)
    print("PASS 4100 FP32 records, class recovered and signed margins in [-128,128], max error",float(err[0]))

def test():
    torch.set_num_threads(1)
    torch.manual_seed(80525)
    mask_test()
    codec_test()
    m = SimpleNamespace(embed=torch.randn(563,24)*.11,g=torch.randn(24)*.12)
    k = torch.tensor([2,2,4,4,4,4])
    y = torch.tensor([0,1,0,1,2,3])
    ax = basis(m)
    h = torch.randn(6,8,24,dtype=DT)
    v = torch.randn(6,8,90,dtype=DT)
    cal = torch.randn(16,90)
    old_h = h + torch.randn_like(h)*.025
    for arm in "FGH":
        w = Mode(m,ax,v,h,k,y,arm)
        val,jac = w.jac()
        assert not val.requires_grad and not jac.requires_grad
        ref = direct(m,v,h,k,y,arm)
        errval = float((ref-val).abs().max())
        assert errval<1.e-10
        errjac = 0.
        for direction in range(4):
            d = torch.randn_like(w.z)
            if direction==0:d[:,-1]=0
            dh = d@ax[0].T
            eps = 2.e-6
            fd = (direct(m,v,h+eps*dh,k,y,arm)-direct(m,v,h-eps*dh,k,y,arm))/(2*eps)
            expected = (jac*d[:,None]).sum((-1,-2))
            errjac=max(errjac,float((fd-expected).abs().max()))
        assert errjac<1.e-6
        old,_ = store3(m,ax,v,old_h,k,y,arm)
        update,stats=protect(m,ax,v,h,k,old,arm,cal,.015)
        assert 0.<float(update.norm())<=.015000001
        assert stats["post"]<stats["pre"] and stats["lock"]<1.e-6
        print(f"PASS {arm} target={errval:.3g} directional_J={errjac:.3g} lock={stats['lock']:.3g}")
    # Swap legal A/B output channels. The Gram-based area cannot see this,
    # the signed semantic margin is reversed for each of the binary rows.
    m2 = SimpleNamespace(embed=m.embed.clone(),g=m.g)
    m2.embed[IDS[:2]]=m.embed[IDS[:2][::-1]]
    a=Mode(m,ax,v,h,k,y,"F").value()
    b=Mode(m2,basis(m2),v,h,k,y,"F").value()
    assert torch.allclose(a[:,1:],b[:,1:],atol=1.e-11,rtol=0.)
    assert torch.allclose(a[:2,0],-b[:2,0],atol=1.e-11,rtol=0.)
    assert a[:2,0].abs().min()>.001
    print("PASS code swap, area and format unchanged, binary semantic margins reversed")

if __name__=="__main__":
    with torch.inference_mode(): test()
