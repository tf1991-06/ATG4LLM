"""Online sequence with three-scalar old targets, no old classifiers/teacher vectors."""
from feature3 import *
from semantic import Mode,store3,protect,decode
METHODS='FGH'
def seed(m,ax,d,t):
    tag=f'd{d}_{t}'
    c=read(BASE/(tag+'_start.pt'))['coef']
    rows=m.data[t,'train'+str(d)][:BUF]
    y=torch.tensor([b for _,b in rows]);k=torch.full_like(y,NCLASS[t])
    p=e.pack([a for a,_ in rows]);x=m.embed[p[0]]
    goals={a:[] for a in METHODS}
    checks=[]
    for i in range(24):
        v,h=block(m,x,p,i)
        x=h.add_((v@c[i].T)@m.a.float().T)
        ix=idxs(p,i); vx=v[ix];hh=x[ix]
        for a in METHODS:
            if a=='F':
                g,err=store3(m,ax[i],vx,hh,k,y,a)
                assert g.shape==(32,3)
                checks.append([i+1,*err.tolist()])
            elif a=='G':
                g=g.clone()
                gold=(hh[:,-1].double()*m.u[y]).sum(-1)/rms(hh[:,-1].double()).squeeze(1)
                g[:,1]=gold.float()
            elif a=='H':
                g=g.clone();g[:,1]=0
            goals[a].append(g)
    for a in METHODS:np.save(BASE/(tag+'_'+a+'.npy'),torch.stack(goals[a]).numpy())
    np.savetxt(BASE/(tag+'_quantization.csv'),checks,delimiter=',',header='layer,margin,area,format')
    e.log('seed',d,t)

from safetensors.torch import save_file
import sys,csv,time,gc
ALPHA=(.03,.003)
def dump(name,rows):
    with (DEST/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def current_only(v,h,goal):
    x=v.double()
    residual=goal.double()-h.double()
    left=torch.linalg.solve(x@x.T,residual).T
    assert float(((x@x.T)@left.T-residual).abs().max())<1e-6
    return left,x
def start(m,ax,d,o,arm):
    tag=f'd{d}_{o[0]}'
    c=read(BASE/(tag+'_start.pt'))['coef']
    W=torch.stack([((ax[i][0].T@m.a)@c[i].double()).float() for i in range(23)])
    final=m.a.float()@c[23]
    memory=torch.from_numpy(np.load(BASE/(tag+'_'+arm+'.npy')))
    return W,final,memory
def newinputs(m,d,t):
    # Load the active task only. No labels for old rows are needed.
    rows=m.data[t,'train'+str(d)]
    texts=[a for a,_ in rows]+[a for a,_ in m.data[t,'dev']]
    y=torch.tensor([b for _,b in rows])
    H=read(BASE/(f'd{d}_{t}_current.pt'))['H']
    return texts,y,H
def update(m,ax,W,final,i,v,h,sel,y,k,target,old,arm,counts):
    q=ax[i][0];qf=q.float()
    cal=sel[:CAL,-1];ix=sel[CAL:CAL+BUF]
    vo=v[ix];vc=v[cal]
    if i!=23:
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
    correction,stats=protect(m,ax[i],vo,proposed,counts,old,arm,vc,ALPHA[int(i==23)]*size)
    if i!=23:
        step=(new+correction).float()
        W[i].add_(step)
        h.add_((v@step.T)@qf.T)
    else:
        step=(dense+q@correction).float()
        final.add_(step)
        h.addmm_(v,step.T)
    stats.update(proposal=size,actual=float(step.norm()),cal=float((h[cal]-target).abs().max()) if i==23 else 0.)
    assert stats['actual']>0 and stats['lock']<.001 and stats['cal']<.02
    return h,stats
def stage(m,ax,state,d,o,arm,s,test):
    W,final,mem=state
    assert mem.shape==(24,BUF,3) and mem.is_contiguous() and mem.dtype==torch.float32
    assert mem.untyped_storage().nbytes()==9216
    lines,y,target=newinputs(m,d,o[s])
    assert len(lines)==CAL
    for t in o[:s]:
        lines.extend(z[0] for z in m.data[t,'train'+str(d)][:BUF//s])
    assert len(lines)==CAL+BUF
    counts=torch.tensor([NCLASS[t] for t in o[:s] for _ in range(BUF//s)])
    st=CAL+BUF
    lines.extend(z[0] for z in m.data[o[s],'test'])
    if s==2:lines.extend(test[o[0]])
    p=e.pack(lines);x=m.embed[p[0]]
    rows=[];obs={};snap=time.time()
    # Drop the second half of the old memory layer by layer AFTER its last use.
    for i in range(24):
        v,h=block(m,x,p,i);del x
        sel=idxs(p,i)
        x,r=update(m,ax,W,final,i,v,h,sel,y,NCLASS[o[s]],target,mem[i],arm,counts)
        if s==1:
            take=sel[:BUF//2]
            g,err=store3(m,ax[i],v[take],x[take],torch.full_like(y[:BUF//2],NCLASS[o[s]]),y[:BUF//2],arm)
            mem[i,BUF//2:].copy_(g)
            r['quant']=float(err[0])
        else:r['quant']=0.
        if s==2 and i in LAY:
            obs['h'+str(i+1)]=x[sel[st+128:,-1]].clone().numpy()
        rows.append(dict(stage=s+1,layer=i+1,**r))
        del v,h
    tok,_,z=score(m,x[sel[st:,-1]])
    obs.update(new_token=tok[:128].numpy(),new_logit=z[:128].numpy())
    if s==2:obs.update(token=tok[128:].numpy(),logit=z[128:].numpy())
    e.log(d,o,arm,s+1,len(p[0]),round(time.time()-snap,2))
    return obs,rows
@torch.inference_mode()
def fit(m,ax,d,o,arm,test,keep=False):
    name=f'd{d}_{o}_{arm}'
    if (DEST/(name+'.npz')).exists():return
    t=time.time()
    state=start(m,ax,d,o,arm)
    first,log1=stage(m,ax,state,d,o,arm,1,test)
    mem=state[2]
    np.save(DEST/(name+'_mem.npy'),mem.numpy())
    last,log2=stage(m,ax,state,d,o,arm,2,test)
    for k in first:last[k]=np.stack([first[k],last[k]])
    dump(name+'_layers.csv',log1+log2)
    if keep or d==0:
        save_file(dict(coef=state[0],last=state[1]),str(WEIGHTS/(name+'.safetensors')))
    # Evaluation-only records have no input into the fit stages above.
    np.savez(DEST/(name+'.npz'),**last)
    e.log('finished',name,round(time.time()-t,2))
def main():
    init()
    with torch.inference_mode():
        m=Base();ax=axes(m);ts=items()
        for d in (list(map(int,sys.argv[1].split(','))) if len(sys.argv)>1 else list(range(3))):
            for o in (sys.argv[2].split(',') if len(sys.argv)>2 else ORDERS):
                if not (BASE/f'd{d}_{o[0]}_F.npy').exists():seed(m,ax,d,o[0])
                for arm in (sys.argv[3] if len(sys.argv)>3 else "FG"):
                    assert arm in METHODS
                    fit(m,ax,d,o,arm,ts,keep='--keep' in sys.argv)
                    gc.collect()
if __name__=='__main__':main()
