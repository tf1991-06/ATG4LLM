"""Prepare one set of external, fixed axes and clean inputs from single-task teachers."""
from infra import *
def freeze(m):
    rows=sample.inputs()['wiki']
    hashes=[hashlib.sha256(str(row).encode()).hexdigest() for row in rows]
    assert len(rows)==128
    p=e.pack(rows);x=m.embed[p[0]]
    rng=torch.Generator().manual_seed(302212)
    basis=[]
    for i in range(24):
        _,x=block(m,x,p,i)
        a=x[idxs(p,i)[:,-1]].double()
        a=a/rms(a);a-=a.mean(0)
        _,_,V=torch.linalg.svd(a,full_matrices=False)
        b=V[:3].clone()
        b*=torch.sign(b[torch.arange(3),b.abs().argmax(1)])[:,None]
        rand=torch.linalg.qr(torch.randn(1024,3,dtype=torch.double,generator=rng)).Q.T
        basis.append(torch.stack([rand.float(),b.float()]))
    basis=torch.stack(basis)
    assert basis.shape==(24,2,3,1024)
    np.savez(BASE/'axes.npz',axes=basis.numpy(),U=m.u.numpy(),hashes=hashes)
    e.log('Frozen task-independent axes',list(basis.shape))
def prepare(m,d,t):
    tag=f'd{d}_{t}'
    src=read(teacher_path(t,d))
    co=src['coef'].clone()
    # Standalone model initialization; H is current-task calibration only.
    save({'coef':co},BASE/(tag+'_start.pt'))
    save({'H':src['h'][:CAL].clone()},BASE/(tag+'_current.pt'))
    # No classifier fit here. Copy held-out initial features into a separate scorer directory.
    o=next(o for o in ORDERS if o[0]==t)
    f=ROOT/'benefits'/'results'/f'd{d}_{o}_init_fresh.npz'
    with np.load(f) as z:
        vals=dict(y=z['y'],token=z['tok'][:,0],logit=z['codes'],ty=np.array([y for _,y in m.data[t,'test']]))
        for i in LAY:
            vals['test'+str(i+1)]=z['h'+str(i+1)]
            vals['fit'+str(i+1)]=src['features'][i]['h'][CAL:,-1].numpy()
    np.savez(EVAL/(tag+'.npz'),**vals)
    e.log('Isolated inputs',tag)
if __name__=='__main__':
    init()
    with torch.inference_mode():
        m=Base()
        freeze(m)
        for d in range(3):
            for t in 'SNQ':prepare(m,d,t)
