"""Re-create the independent stage-1 evaluation cache directly from teacher checkpoints."""
from infra import *
@torch.inference_mode()
def create():
    init();m=Base();hold=items()
    folder=ROOT/'benefits/results';folder.mkdir(parents=True, exist_ok=True)
    for d in range(3):
        for o in ORDERS:
            t=o[0];q=read(teacher_path(t,d));W=q['coef']
            f=folder/f'd{d}_{o}_init_fresh.npz'
            assert not f.exists()
            seq=hold[t]+[r for r,_ in m.data[t,'test'][:8]]
            p=e.pack(seq);x=m.embed[p[0]];out={}
            for i in range(24):
                v,h=m.block(x,p,i)
                x=h.add_((v@W[i].T)@m.a.float().T)
                if i in LAY:out[f'h{i+1}']=x[p[3][:192]].numpy()
            token,_,z=score(m,x)
            assert torch.equal(token[-8:],q['token'][CAL:CAL+8])
            out.update(logit=z[:192].numpy(),tok=token[:192,None].numpy(),
                       codes=z[:192].numpy(),y=np.arange(192)%NCLASS[t])
            np.savez(f,**out)
            e.log('Initial scoring',t,d)
if __name__=='__main__':create()
