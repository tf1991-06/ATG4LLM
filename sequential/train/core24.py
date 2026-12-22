"""Actual dense text decoder with a low-rank MLP change at every layer.
The input prefix trie only shares identical, causal token histories.
"""
import torch, numpy as np, os, time, json
import torch.nn.functional as F
from pathlib import Path
import engine as e
import layers, fast, sample
from sample import NCLASS, IDS
P=Path(__file__).resolve().parent
RESULTS=P/'results'
CACHE=P/'.cache'
TEST=128
TRAIN=64
DEV=48
CAL=TRAIN+DEV
BUF=32
L=8
LAY=[7,15,22]
D=3584
codes=torch.tensor(IDS)
def init():
    e.init()
    assert not torch.is_grad_enabled()
    RESULTS.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
def rms(x):
    return (x.square().mean(-1,keepdim=True)+1e-6).sqrt()
def target(k,y):
    return F.one_hot(y,4).double()-torch.as_tensor([1./k if i<k else 0 for i in range(4)])
from layers import norm
proj=F.linear
def full(a,w,groups,depth):
    def u(s):return w['self_attn.'+s+'.weight']
    both=proj(a,u('q_proj')).view(-1,8,512)
    q,gate=both.chunk(2,dim=-1)
    k=proj(a,u('k_proj')).view(-1,2,256)
    v=proj(a,u('v_proj')).view(-1,2,256)
    q=norm(q,u('q_norm'));k=norm(k,u('k_norm'))
    f=1./(1e7**(torch.arange(0,64,2).float()/64))
    angles=torch.outer(depth.float(),f).repeat(1,2)[:,None,:]
    cos=angles.cos();sin=angles.sin()
    for a0 in (q,k):
        x=a0[...,:64]
        a0[...,:64]=x*cos+torch.cat([-x[...,32:],x[...,:32]],-1)*sin
    h=torch.empty(len(a),8,256)
    for grid,r,c,dst in groups:
        y=F.scaled_dot_product_attention(q[grid].transpose(1,2),k[grid].transpose(1,2).repeat_interleave(4,dim=1),
          v[grid].transpose(1,2).repeat_interleave(4,dim=1),is_causal=True)
        h[dst]=y.transpose(1,2)[r,c]
    return proj(h.mul_(gate.sigmoid()).flatten(1),u('o_proj'))

class Base:
    def __init__(self):
        self.embed=e.readkey(e.E)
        self.g=e.readkey(e.G)
        self.u=(self.embed[codes]*(1+self.g)).double()
        self.a=torch.linalg.solve(self.u@self.u.T,self.u).T.contiguous()
        self.ws=[e.loadlayer(i) for i in range(24)]
        assert (self.u@self.a-torch.eye(4)).abs().max()<1e-10
        self.data=sample.load()
        e.log('loaded')
    def block(self,x,pack,i):
        ids,depth,groups,last,paths=pack
        w=self.ws[i]
        a=layers.norm(x,w['input_layernorm.weight'])
        h=(full(a,w,groups,depth) if e.TYPES[i]=='full_attention' else fast._linear(a,w.__getitem__,groups,0,None,None)[0])
        h.add_(x)
        del a
        if i==23:h=h[last]
        a=layers.norm(h,w['post_attention_layernorm.weight'])
        v=F.silu(a@w['mlp.gate_proj.weight'].T,inplace=True)
        v.mul_(a@w['mlp.up_proj.weight'].T)
        h.addmm_(v,w[e.D].T)
        return v,h
    def predict(self,h):
        norm=layers.norm(h,self.g)
        best=torch.full((len(h),),-torch.inf)
        token=torch.zeros(len(h),dtype=torch.long)
        for j,m in enumerate(self.embed.split(16384)):
            logits=norm@m.T
            b,z=logits.max(1)
            token=torch.where(b>best,z+j*16384,token);best=torch.maximum(best,b)
        return token,norm@self.embed[codes].T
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
def taskdata(m,t,draw):
    return m.data[t,'train'+str(draw)]+m.data[t,'dev']+m.data[t,'test'][:TEST]
def save(data,path):
    q=path.with_suffix('.tmp')
    torch.save(data,q);q.replace(path)
def read(path):return torch.load(path,map_location='cpu',weights_only=True)
def choose(pack):
    return torch.tensor([row[-L:] for row in pack[-1]])
def score(m,h):
    tok,z=m.predict(h)
    match=tok[:,None]==codes
    return tok,torch.where(match.any(1),match.long().argmax(1),-1),z
def teacher_path(t,draw):return CACHE/f'teacher{draw}{t}.pt'
@torch.inference_mode()
def teacher(m,t,draw):
    start=time.time()
    rows=taskdata(m,t,draw)
    y=torch.tensor([j for _,j in rows[:TRAIN]])
    p=e.pack([x for x,j in rows]);last=p[3];sel=choose(p)
    x=m.embed[p[0]]
    coef=[];refs=[];features={};audit=[]
    for i in range(24):
        v,h=m.block(x,p,i);del x
        tr=last[:TRAIN] if i!=23 else slice(0,TRAIN)
        b=inject(m,v[tr],h[tr],y,NCLASS[t]) if i!=23 else teacher_final(m,v[tr],h[tr],y)
        coef.append(b.float())
        delta=(v@coef[-1].T)@m.a.float().T
        audit.append([float(b.norm()),float(delta[tr].norm()/h[tr].norm()),float(delta.norm()/h.norm())])
        x=h.add_(delta)
        if i!=23:
            r={'v':v[sel[:BUF]],'h':x[sel[:BUF]],'train':x[sel[:TRAIN,-1]].clone()}
            refs.append(r)
            if i in LAY:
                features[i]={'h':x[sel],'v':v[sel[CAL:]]}
        del h,delta,v
        if i%8==7:e.log('teacher',t,draw,i+1,len(p[0]),round(time.time()-start,2))
    token,full,z=score(m,x)
    data=dict(t=t,coef=torch.stack(coef),refs=refs,features=features,h=x,token=token,full=full,z=z,audit=torch.tensor(audit))
    save(data,teacher_path(t,draw))
    e.log('teacher done',t,draw,'seconds',round(time.time()-start,1),'rel',np.round(np.array(audit)[[0,11,22,23],1],5),'dev',round(float((full[TRAIN:CAL]==torch.tensor([j for _,j in rows[TRAIN:CAL]])).float().mean()),4))
    return data
if __name__=='__main__':
    import sys
    init()
    with torch.inference_mode():
        m=Base()
        for d in sys.argv[1:]:
            for t in 'SNQ':
                if not teacher_path(t,int(d)).exists():teacher(m,t,int(d))
