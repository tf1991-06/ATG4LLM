"""Standalone synthetic checks for the CPU semantic updates."""
from types import SimpleNamespace

import torch

from semantic import (Mode, encode, decode, store3, protect, codes, Readout,
                      teacher_step, update, make_axes, initial_weights, standalone, advance)

IDS = codes.tolist()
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
        mid = {"F":area[i],"G":last[IDS[g]]}[arm]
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

def sweep():
    # Each call supplies synthetic local inputs for a particular block.
    # The caller would normally compute these from the previous block.
    m = Readout(torch.randn(513, 24) * .11, torch.randn(24) * .12)
    ax = list(make_axes(m, torch.randn(24, 128, 24)))
    assert len(ax) == 24
    y = torch.arange(64) % 4
    counts = torch.tensor([2] * 16 + [4] * 16)
    old_labels = torch.arange(32) % counts
    sel = torch.arange(144 * 8).reshape(144, 8)
    replay = sel[112:]
    samples, coef = [], []
    for i in range(24):
        v = torch.randn(sel.numel(), 160)
        h = torch.randn(sel.numel(), 24)
        hidden, c = teacher_step(m, i, v, h.clone(), sel, y, 4)
        samples.append((v, h, hidden))
        coef.append(c)
    for arm in "FG":
        w, final = initial_weights(m, ax, coef)
        mem = torch.stack([store3(m, ax[i], v[replay], t[replay], counts, old_labels, arm)[0]
                           for i, (v, _, t) in enumerate(samples)])
        assert mem.shape == (24, 32, 3) and mem.untyped_storage().nbytes() == 9216
        for i, (v, h, t) in enumerate(samples):
            target = t[sel[:112, -1]] + .01
            pred, stats = update(m, ax, w, final, i, v, h.clone(), sel,
                                 y, 4, target, mem[i], arm, counts)
            weight = ax[i][0].float() @ w[i] if i < 23 else final
            assert torch.allclose(pred, h + v @ weight.T, rtol=1e-5, atol=1e-4 if i == 23 else 1e-5)
            assert stats['post'] <= stats['pre'] and stats['lock'] < 1e-6
            assert stats['corr'] > 0 and stats['corr'] <= stats['cap'] + 1e-10
            if i == 23:
                assert stats['cal'] < 1e-5
        print(f"PASS {arm} all 24 updates, 9216-byte memory and merged weights")


def sequence():
    # Run the wrappers on a small, frozen, synthetic decoder.
    m = Readout(torch.randn(513, 24) * .11, torch.randn(24) * .12)
    ax = list(make_axes(m, torch.randn(24, 128, 24)))
    inputs = [torch.randn(112, 8, 24) for _ in range(3)]
    widths = [2, 4, 4]
    labels = [torch.arange(64) % k for k in widths]
    frozen = torch.randn(24, 24, 160)
    output = torch.randn(24, 160, 24) * .005

    def block(i, x):
        v = torch.sin(x @ frozen[i])
        h = x + v @ output[i]
        return v, h, torch.arange(len(x)).reshape(-1, 8)

    def teach(i, arm=None):
        return standalone(m, inputs[i].flatten(0, 1), block, labels[i], widths[i], ax, arm)

    goals = [teach(i)[1] for i in (1, 2)]
    for arm in "FG":
        coef, _, mem = teach(0, arm)
        state = (*initial_weights(m, ax, coef), mem)
        initial = mem.clone()
        for i in (1, 2):
            old = [x[:32 // i] for x in inputs[:i]]
            x = torch.cat([inputs[i], *old]).flatten(0, 1)
            counts = torch.tensor(widths[:i]).repeat_interleave(32 // i)
            end, stats = advance(m, ax, state, x, block, labels[i], widths[i],
                                 goals[i - 1], arm, counts, refresh=(i == 1))
            assert len(stats) == 24 and torch.isfinite(end).all()
            assert torch.equal(mem[:, :16], initial[:, :16])
            assert not torch.equal(mem[:, 16:], initial[:, 16:])
            if i == 1:
                mid = mem.clone()
            else:
                assert torch.equal(mid, mem)
        print(f"PASS {arm} synthetic three-task sequence and memory refresh")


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
    for arm in "FG":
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
    with torch.inference_mode():
        test()
        sweep()
        sequence()
