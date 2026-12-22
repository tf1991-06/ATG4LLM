"""At the first acquisition create separate memory images for each condition."""
from feature3 import *
@torch.inference_mode()
def seed(m,ax,d,t):
    tag=f'd{d}_{t}'
    co=read(BASE/(tag+'_start.pt'))['coef']
    rows=m.data[t,'train'+str(d)][:BUF]
    p=e.pack([x for x,_ in rows]);x=m.embed[p[0]]
    targets={k:[] for k in METHODS}
    for i in range(24):
        v,h=block(m,x,p,i)
        x=h.add_((v@co[i].T)@m.a.float().T)
        ix=idxs(p,i); vx=v[ix];hh=x[ix]
        for k in METHODS:targets[k].append(pack3(ax[i],vx,hh,k))
    for k in METHODS:
        mem=torch.stack(targets[k]).numpy()
        assert mem.shape==(24,32,3) and mem.nbytes==9216
        np.save(BASE/(tag+'_'+k+'.npy'),mem)
    e.log('seed',d,t)
if __name__=='__main__':
    init()
    with torch.inference_mode():
        m=Base();ax=axes(m)
        for d in range(3):
            for t in 'SNQ':seed(m,ax,d,t)
