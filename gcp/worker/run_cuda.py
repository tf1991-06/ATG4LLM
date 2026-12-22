"""GPU sequential comparison. Use after public_inputs.py and fetch_size.py."""
import os,json,sys,resource,time,gc,csv,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
import gpublock as fb
from solver_cuda import inject,teacher_final,pack3,update
from generic_block import BlockRunner
import score_probes as sp
torch.set_num_threads(int(os.getenv('CORES','8')))
torch.set_num_interop_threads(1)
torch.manual_seed(3511)
torch.set_grad_enabled(False)
DEVICE=torch.device(os.environ.get("ATG_DEVICE","cuda"))
if DEVICE.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA not available")
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_float32_matmul_precision("highest")
fb.set_device(DEVICE)

def log(*args):print(time.strftime('%H:%M:%S'),*args,round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),'MiB',flush=True)
def load(f):return torch.load(f,map_location=DEVICE,weights_only=True)
def save(x,f):
    p=f.with_suffix('.tmp')
    torch.save(x,p);p.replace(f)
def write(name,rows):
    with open(name,'w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def tokenids(data):
    used=set(sp.CODES.tolist())
    for t in 'SNQ':
        for tok in data[t].values():
            for seq in tok:used.update(seq)
    for seq in data['wiki']:used.update(seq)
    return torch.tensor(sorted(used))
PREFIX='model.language_model.'
EMB=PREFIX+'embed_tokens.weight';HEAD='lm_head.weight';GAIN=PREFIX+'norm.weight'
def build_model_path(folder):
    cfg=json.load(open(folder/'config.json'))
    path=folder/('index.json' if (folder/'index.json').exists() else 'model.safetensors.index.json')
    mp=json.load(open(path))['weight_map']
    return cfg,mp
class Files:
    def __init__(self,folder):
        self.home=folder
        self.cfg,self.mp=build_model_path(folder)
        fb.configure(self.cfg)
        self.cache={}
        self.handles={}
        for fn in set(self.mp.values()):
            self.handles[fn]=safe_open(folder/fn,framework='pt')
        self.head=EMB if self.cfg['tie_word_embeddings'] else HEAD
    def tensor(self,k):return self.handles[self.mp[k]].get_tensor(k)
    def layer(self,i):
        p=PREFIX+f'layers.{i}.'
        if i not in self.cache:
            self.cache[i]={k[len(p):]:self.tensor(k).to(DEVICE,dtype=torch.float32) for k in self.mp if k.startswith(p)}
        return self.cache[i]
    def basics(self,ids):
        return self.tensor(EMB)[ids].float().to(DEVICE),self.tensor(GAIN).float().to(DEVICE),self.tensor(self.head)[sp.CODES.tolist()].float().to(DEVICE)
    def headparts(self):
        if not hasattr(self,'projection'):
            self.projection=self.tensor(self.head).to(DEVICE,dtype=torch.float32)
        for w in self.projection.split(16384):yield w
class Net:
    def __init__(self,folder,store):
        self.folder=folder;self.store=store
        for k in ('base','scores','logs','check'):(folder/k).mkdir(exist_ok=True,parents=True)
        self.base=folder/'base'
        self.cfg=store.cfg;c=self.cfg['text_config']
        self.n=c['num_hidden_layers'];self.h=c['hidden_size']
        self.layers=(8,16,23) if self.n==24 else (11,21,31)
        sp.DIM=self.h;sp.LAYERS=self.layers
        self.data=json.load(open('.inputs.json'))
        ids=tokenids(self.data)
        self.map=torch.full((248320,),-1,dtype=torch.long,device=DEVICE);self.map[ids]=torch.arange(len(ids),device=DEVICE)
        self.table,self.g,self.code=store.basics(ids)
        self.u=(self.code*(1+self.g)).double()
        self.a=torch.linalg.solve(self.u@self.u.T,self.u).T.contiguous()
        assert (self.u@self.a-torch.eye(4,device=DEVICE)).abs().max()<1.e-10
        log(folder,self.h,self.n,self.layers,'vocab tied',self.cfg['tie_word_embeddings'])
    def embed(self,ids):
        idx=self.map[ids];assert idx.min()>=0
        return self.table[idx]
    def predict(self,h):
        n=fb.norm(h,self.g)
        v=torch.full((len(h),),-torch.inf,device=DEVICE);a=torch.zeros(len(h),dtype=torch.long,device=DEVICE)
        shift=0
        for weight in self.store.headparts():
            score,tok=(n@weight.T).max(-1)
            a=torch.where(score>v,tok+shift,a)
            v=torch.maximum(score,v);shift+=len(weight)
        assert shift==248320 and v.isfinite().all()
        return a.cpu().numpy(),(n@self.code.T).cpu().numpy()
    def prepare(self):
        f=self.base/'axes.pt'
        if not f.exists():
            p=fb.package(self.data['wiki']);x=self.embed(p[0])
            rng=torch.Generator().manual_seed(302212);basis=[]
            for i in range(self.n):
                v,x=fb.block(x,p,self.store.layer(i));del v
                a=x[p[3][:,-1]].double().cpu();a/=fb.rms(a);a-=a.mean(0)
                _,_,vt=torch.linalg.svd(a,full_matrices=False)
                b=vt[:3].clone();b*=torch.sign(b[torch.arange(3),b.abs().argmax(1)])[:,None]
                rand=torch.linalg.qr(torch.randn(self.h,3,dtype=torch.double,generator=rng)).Q.T
                basis.append(torch.stack([rand.float(),b.float()]))
            save(torch.stack(basis),f)
            log('PCA complete')
        self.ax=[]
        for v in load(f).double():
            q,r=torch.linalg.qr(torch.vstack((self.u,*v)).T)
            assert r.diagonal().abs().min()>1e-5
            self.ax.append((q.contiguous(),r.contiguous()))
    def check(self):
        f=self.folder/'check/initial.json'
        if f.exists():return
        ref=BlockRunner(self.cfg)
        lines=[self.data[t]['test'][j] for j in range(2) for t in 'SNQ']
        p=fb.package(lines);x=self.embed(p[0])
        z=self.embed(torch.tensor([s+[s[-1]]*(max(map(len,lines))-len(s)) for s in lines]))
        checks=[]
        for i in range(self.n):
            w=self.store.layer(i)
            v,x=fb.block(x,p,w)
            u,z=ref(z,w,i)
            def err(a,b):
                raw=torch.cat([b[j,:len(s)] for j,s in enumerate(lines)])
                packed=torch.cat([a[s] for s in fb.pack(lines)[4]])
                return float((raw-packed).norm()/raw.norm())
            checks.append([i+1,err(v,u),err(x,z)])
            del w,u,v
        h=x[p[3][:,-1]];zz=z[torch.arange(len(z)),torch.tensor(list(map(len,lines)))-1]
        yo,_=self.predict(torch.cat([h,zz]))
        rec={'max_relative':np.max(checks,0)[1:].tolist(),'top_agree':int((yo[:6]==yo[6:]).sum()),'values':checks}
        assert max(rec['max_relative'])<.001 and rec['top_agree']==6,rec
        f.write_text(json.dumps(rec));log('check',rec['max_relative'],rec['top_agree'])
class Teacher:
    def __init__(self,m,d,t):
        self.m=m;self.t=t;self.tag=f'd{d}_{t}';self.s=m.base/self.tag
        self.k=sp.NC[t];self.y=torch.arange(64,device=DEVICE)%self.k
        rows=m.data[t]
        self.p=fb.package(rows['train'+str(d)]+rows['dev']+rows['test']+rows['replication'])
        self.x=m.embed(self.p[0])
        self.ob={};self.coef=[];self.mem={a:[] for a in sp.METHODS}
    def layer(self,i,w):
        m=self.m;last=i==m.n-1
        v,h=fb.block(self.x,self.p,w,last)
        sel=self.p[3] if not last else torch.arange(len(self.p[3])*8,device=DEVICE).view(-1,8)
        tr=sel[:64,-1]
        b=inject(m,v[tr],h[tr],self.y,self.k) if not last else teacher_final(m,v[tr],h[tr],self.y)
        self.coef.append(b.float())
        h.add_((v@b.float().T)@m.a.float().T)
        ix=sel[:32]
        vo=v[ix];ho=h[ix]
        for a in sp.METHODS:self.mem[a].append(pack3(m.ax[i],vo,ho,a))
        if i+1 in m.layers:
            self.ob[f'fit{i+1}']=h[sel[112:240,-1]].cpu().numpy()
            self.ob[f'test{i+1}']=h[sel[240:,-1]].cpu().numpy()
        if last:
            save(torch.stack(self.coef),self.s.with_suffix('.pt'))
            save(h[sel[:112,-1]],self.s.with_suffix('.current'))
            for arm,a in self.mem.items():np.save(str(self.s)+'_'+arm+'.npy',torch.stack(a).cpu().numpy())
            self.ob.update(y=np.arange(192)%self.k,ty=np.arange(128)%self.k)
            self.x=h[sel[240:,-1]]
        else:self.x=h
    def finish(self,token,logit):
        self.ob.update(token=token,logit=logit)
        np.savez(self.s.with_suffix('.npz'),**self.ob)
        log('teacher',self.tag,'tok acc',round(float((token==sp.CODES[self.ob['y']]).mean()),4))
def teachers(m,d):
    batch=[Teacher(m,d,t) for t in 'SNQ' if not (m.base/f'd{d}_{t}.npz').exists()]
    if not batch:return
    log('teachers begin',d)
    for i in range(m.n):
        w=m.store.layer(i)
        for t in batch:t.layer(i,w)
        del w
        if not (i+1)%4:log('teachers',d,i+1)
    tok,z=m.predict(torch.cat([t.x for t in batch]))
    for t,tt,zz in zip(batch,np.array_split(tok,len(batch)),np.array_split(z,len(batch))):t.finish(tt,zz)
def assess(m,tag,obs):
    """Pure offline scoring from initial features. No scores returned to updates."""
    with np.load(m.base/(tag+'.npz')) as start:
        k=sp.NC[tag[-1]]
        y,params,scores,ini,ic=sp.initial(start,k)
        o=next(o for o in sp.ORDERS if o[0]==tag[-1])
        z=sp.score(obs,(y,params,scores,ini,ic),o)
        before=[];after=[]
        for l in m.layers:
            Q=m.ax[l-1][0].cpu().numpy()
            def orth(a):
                d=a.astype('d');return d-(d@Q)@Q.T
            pars=sp.fit(orth(start['fit'+str(l)]),start['ty'],k)
            assert abs(pars[1]@Q).max()<1.e-9
            for src,li in [(start['test'+str(l)],before),(obs['h'+str(l)],after)]:
                li.append(sp.predict(orth(src),pars)[0].argmax(1)==y)
        z.update(before_orth=np.array(before),after_orth=np.array(after),token=obs['token'],
                 initial_token=start['token'],new_token=obs['new_token'],new_logit=obs['new_logit'],logit=obs['logit'])
        return z
class Trial:
    def __init__(self,m,d,o,a):
        self.d=d;self.o=o;self.a=a;self.m=m
        self.tag=f'd{d}_{o[0]}';self.name=f'd{d}_{o}_{a}'
        c=load(m.base/(self.tag+'.pt'))
        self.W=torch.stack([((m.ax[i][0].T@m.a)@c[i].double()).float() for i in range(m.n-1)])
        self.last=c[-1].clone()
        self.mem=torch.from_numpy(np.load(m.base/(self.tag+'_'+a+'.npy'))).to(DEVICE)
        self.logs=[];self.ob={};self.checks=[];self.snapshots=[]
    def begin(self,s):
        m=self.m;self.s=s;t=self.o[s]
        assert self.mem.shape==(m.n,32,3) and self.mem.dtype==torch.float32 and self.mem.isfinite().all()
        assert self.mem.untyped_storage().nbytes()==m.n*32*12
        self.snapshots.append(self.mem.cpu().numpy().copy())
        self.k=sp.NC[t];self.y=torch.arange(64,device=DEVICE)%self.k
        self.goal=load(m.base/f'd{self.d}_{t}.current')
        tr=f'train{self.d}'
        a=m.data[t][tr]+m.data[t]['dev']
        for u in self.o[:s]:a+=m.data[u][tr][:32//s]
        assert len(a)==144
        a+=m.data[t]['test']
        if s==2:a+=m.data[self.o[0]]['replication']
        self.p=fb.package(a);self.x=m.embed(self.p[0])
        self.sel=self.p[3]
        self.altidx=[0,21,42,63,100,121,142,163]
        if s==2 and self.d==0:
            self.alt=BlockRunner(m.cfg)
            ls=[a[272+i] for i in self.altidx]
            self.loc=torch.tensor([len(row)-1 for row in ls],device=DEVICE)
            self.xalt=m.embed(torch.tensor([r+[r[-1]]*(1+int(self.loc.max())-len(r)) for r in ls]))
    def advance(self,i,w):
        m=self.m;last=i==m.n-1
        v,h=fb.block(self.x,self.p,w,last)
        del self.x
        sel=self.sel if not last else torch.arange(len(self.sel)*8,device=DEVICE).view(-1,8)
        if last and self.s==1:self.last=m.a.float()@self.last
        self.x,rec=update(m,m.ax,self.W,self.last,i,v,h,sel,self.y,self.k,self.goal,self.mem[i],self.a)
        self.logs.append(dict(stage=self.s+1,layer=i+1,**rec))
        if self.s==1:
            ix=sel[:16];self.mem[i,16:].copy_(pack3(m.ax[i],v[ix],h[ix],self.a))
        if self.s==2 and i+1 in m.layers:
            self.ob['h'+str(i+1)]=h[sel[272:,-1]].cpu().numpy()
        del v,h
        if self.s==2 and self.d==0:
            # Fresh weight matrix, dense merged update, independent non-trie decoder.
            alt=w.copy();key='mlp.down_proj.weight'
            if not last:alt[key]=torch.addmm(w[key],m.ax[i][0].float(),self.W[i])
            else:alt[key]=w[key]+self.last
            _,self.xalt=self.alt(self.xalt,alt,i)
            if i+1 in m.layers:
                a=self.x[sel[272:,-1][self.altidx]]
                b=self.xalt[torch.arange(len(self.loc),device=DEVICE),self.loc]
                self.checks.append((i+1,float((b-a).norm()/a.norm()),b.cpu().numpy()))
        if last:
            self.x=self.x[sel[144:,-1]]
            if self.s==2:
                del self.W,self.last
                if self.d==0:self.x=torch.cat([self.x,self.xalt[torch.arange(len(self.loc),device=DEVICE),self.loc]])
            del self.goal,self.p,self.sel
    def end(self,tok,z):
        if self.s==1:
            self.ob.update(new_token=tok.copy(),new_logit=z.copy())
        else:
            for k,val in [('new_token',tok),('new_logit',z)]:
                self.ob[k]=np.stack([self.ob[k],val[:128]])
            self.ob.update(token=tok[128:320],logit=z[128:320])
            m=self.m;f=m.folder/'logs'
            if self.d==0:
                diag=dict(top=int((tok[320:]==self.ob['token'][self.altidx]).sum()),n=len(self.altidx),probes=0,max_relative=0.)
                with np.load(m.base/(self.tag+'.npz')) as q:
                    for l,err,b in self.checks:
                        pars=sp.fit(q['fit'+str(l)],q['ty'],sp.NC[self.o[0]])
                        def classify(a):
                            x=a.astype('d');x=x/np.sqrt((x*x).mean(axis=1,keepdims=True)+1e-6)
                            return ((x-pars[0])@pars[1].T).argmax(1)
                        diag['probes']+=int((classify(b)==classify(self.ob['h'+str(l)][self.altidx])).sum())
                        diag['max_relative']=max(diag['max_relative'],err)
                assert diag['max_relative']<.002,diag
                (m.folder/'check'/(self.name+'.json')).write_text(json.dumps(diag))
            vals=assess(m,self.tag,self.ob)
            write(f/(self.name+'.csv'),self.logs)
            np.save(f/(self.name+'_targets.npy'),np.stack(self.snapshots))
            path=m.folder/'scores'/(self.name+'.npz')
            with path.with_suffix('.tmp').open('wb') as w:np.savez_compressed(w,**vals)
            path.with_suffix('.tmp').replace(path)
            hit=vals['before'];ret=100*np.mean((hit&vals['after']).sum(-1)/hit.sum(-1))
            log('finished',self.name,round(ret,3))
        del self.x
def fit(m,d,o,methods):
    batch=[Trial(m,d,o,a) for a in methods if not (m.folder/'scores'/f'd{d}_{o}_{a}.npz').exists()]
    if not batch:return
    for s in (1,2):
        for t in batch:t.begin(s)
        log('begin',d,o,methods,s+1,len(batch[0].x))
        for i in range(m.n):
            w=m.store.layer(i)
            for t in batch:t.advance(i,w)
            del w
            if not (i+1)%4:log('block',d,o,s+1,i+1)
        tok,z=m.predict(torch.cat([t.x for t in batch]))
        for t,tt,zz in zip(batch,np.array_split(tok,len(batch)),np.array_split(z,len(batch))):t.end(tt,zz)
        gc.collect()
@torch.inference_mode()
def main():
    args=argparse.ArgumentParser()
    args.add_argument('size',choices=['0.8','2','4','9'])
    args.add_argument('--draws',default='012')
    args.add_argument('--orders',default='SNQ,NQS,QSN')
    args.add_argument('--methods',default='ABCDE')
    args.add_argument('--batch',type=int,default=1)
    opts=args.parse_args()
    folder=Path('m'+opts.size)
    store=Files(folder)
    m=Net(folder,store);assert not torch.is_grad_enabled()
    m.check();m.prepare()
    for d in map(int,opts.draws):
        teachers(m,d)
        for o in opts.orders.split(','):
            for j in range(0,len(opts.methods),opts.batch):fit(m,d,o,opts.methods[j:j+opts.batch])
    if DEVICE.type=='cuda':log('peak CUDA allocated GiB',torch.cuda.max_memory_allocated()/2**30)
    log('done',folder)
if __name__=='__main__':main()
