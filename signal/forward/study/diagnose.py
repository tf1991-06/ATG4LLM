"""Compress old coordinates. Create only label-free risk and post-hoc readout adjustments."""
from diagnostic import unit,rms,scores,probe,gram,dist,np,Path
from repair_scout import proj,ridge
import itertools,hashlib
ORD=['SNQ','NQS','QSN']
LAYERS=[8,16,23]
ROOT=Path(__file__).resolve().parent
MEM=32
def compressed(feats,ty,before,after):
    # Reconstruct both centered Grams with at most 3 FP32 coordinates from the old query.
    m,U,C=proj(rms(feats),ty)
    h,v=rms(before),rms(after)
    k=len(C)
    z=unit(h-m)
    saved=np.zeros((len(z),3),np.float32)
    saved[:,:k-1]=z@U
    f=saved[:,:k-1].astype('d')
    g=unit(v-m)@U
    Q=f@(U.T@C.T);R=g@(U.T@C.T)
    def virt(x):
        # Orthogonal complement summarized by its length. Its orientation cannot change the Gram.
        anchors=np.column_stack((C@U,np.zeros(k)))
        anchor=np.broadcast_to(anchors,(len(x),*anchors.shape))
        row=np.column_stack((x,np.sqrt((1-np.square(x).sum(1)).clip(0))))
        return gram(np.concatenate((anchor,row[:,None]),axis=1))
    A=virt(f); B=virt(g)
    eye=np.eye(k)
    T=gram(np.concatenate([np.broadcast_to(eye,(k,k,k)),eye[:,None]],1))
    old=dist(A[:,None],T[None]).argmin(1)
    r=dist(A,T[old]);t=dist(B,T[old]);a=dist(A,B);s=(a+r+t)/2
    label=Q.argmax(1)
    ii=np.arange(len(h))
    margin=np.where(np.arange(k)==label[:,None],-np.inf,R).max(1)-R[ii,label]
    risk={'half_perimeter':s,'oriented_excess':s-r,'gram_motion':a,'template_delta':t-r,
          'centroid_shift':dist(Q,R),'negative_margin':margin,'confidence_drop':Q.max(1)*(Q.max(1)-R[ii,label]),
          'centered_shift':dist(z,unit(v-m)),'rms_l2':dist(h,v)}
    # Checks on the reconstruction. Full old vectors are needed by two diagnostic baselines only.
    ref=scores(feats,ty,before,after)
    for key in ('half_perimeter','gram_motion','centroid_shift','negative_margin'):
        assert np.max(np.abs(risk[key]-ref[key]))<1e-5,key
    shift=(f-g)*np.linalg.norm(v-m,axis=1,keepdims=True)
    original_scale=np.linalg.norm(h-m,axis=1,keepdims=True).astype('f')
    exact=f*original_scale-(v-m)@U
    return shift,exact,risk,U

def measure(fit,ty,first,last,labels,mem0,mem1,rng):
    raw=scores(fit,ty,first,last)
    # Test compressed reconstruction on the full 128 support examples as well.
    _,_,recon,_=compressed(fit,ty,first,last)
    assert np.array_equal(np.argsort(-raw['half_perimeter'])[:51],np.argsort(-recon['half_perimeter'])[:51]) or \
           set(np.argsort(-raw['half_perimeter'])[:51])==set(np.argsort(-recon['half_perimeter'])[:51])
    resids={k:np.max(abs(raw[k]-recon[k])) for k in ('half_perimeter','centroid_shift','gram_motion')}
    ok,lost=probe(fit,ty,first,last,labels)
    raw['perm_half']=raw['half_perimeter'][rng.permutation(len(ok))]
    raw['oriented_excess']=raw['half_perimeter']-raw['initial_template']
    res={**{'diag_'+k:v for k,v in raw.items()},'ok':ok,'lost':lost}
    res.update({'check_'+k:v for k,v in resids.items()})
    ref=fit[:64];ry=ty[:64]
    sep=scores(ref,ry,first,last)
    good,err=probe(fit[64:],ty[64:],first,last,labels)
    for k in ('centroid_shift','gram_motion','negative_margin','half_perimeter','batch_combo','centered_shift'):
        res['sep_'+k]=sep[k]
    res['good']=good;res['err']=err
    # Probe-independent patch. The matrix W is *only* used to score the modified feature.
    shift,_,prior,U=compressed(ref,ry,first,last)
    m,W=ridge(rms(fit[64:]),ty[64:])
    end=rms(last)-m
    f=lambda x: (x@W).argmax(1)==labels
    assert np.array_equal(f(end),~err)
    k=int(len(labels)*.20)
    hit=f(end+shift@U.T)
    res['p_raw']=~err;res['p_all']=hit
    # Exact expectation over uniform subsets of the same size.
    res['p_random']=(1-k/len(hit))*(~err)+k/len(hit)*hit
    for key,r in prior.items():
        ix=np.argsort(-r,kind='stable')[:k]
        tmp=(~err).copy()
        tmp[ix]=hit[ix]
        res['p_'+key]=tmp
    # Apply a single fixed translation fitted on old replay. No old test input at deployment.
    dc,dc4,risk,U=compressed(ref,ry,mem0,mem1)
    res['gen_raw']=~err
    for name,s in {**risk,'uniform':np.zeros(len(dc))}.items():
        rel=np.exp(-np.clip((s-s.mean())/max(s.std(),1e-10),-3,3))
        w=rel/rel.sum()
        for size,xx in [('3',dc),('4',dc4)]:
            offset=(w@xx)@U.T
            res['gen_'+size+'_'+name]=f(end+offset)
    return res

def stack(cells):
    return {k:np.stack([a[k] for a in cells]) for k in cells[0]}
def run(name='verify'):
    out=[];answer=[]
    rng=np.random.default_rng(232666)
    for o,d in itertools.product(ORD,range(3)):
        t=o[0];k=2 if t=='S' else 4
        with np.load(ROOT/f'evaldata/d{d}_{t}.npz') as a,np.load(ROOT.joinpath('evaldata').resolve().parent/f'results/d{d}_{o}_G.npz') as b, \
            np.load(f'cache/{name}_{d}_{t}_init.npz') as before,np.load(f'cache/{name}_{d}_{t}_G.npz') as after:
            n=len(before['token']);y=np.arange(n)%k
            code=np.array([357,417,351,414])
            aa={}
            for k0,snap in [('init',before),('end',after)]:
                aa[k0+'_choice']=snap['logit'][:,:k].argmax(1)==y
                aa[k0+'_full']=snap['token']==code[y]
            row=[]
            for l in LAYERS:
                z=measure(a['fit'+str(l)],a['ty'],before['h'+str(l)],after['h'+str(l)],y,
                          a['test'+str(l)][:MEM],b['h'+str(l)][:MEM],rng)
                row.append(z)
            out.append(stack(row));answer.append(aa)
    stats=stack(out)
    stats.update(stack(answer))
    np.savez_compressed('results/audit.npz',**stats)
if __name__=='__main__':run()
